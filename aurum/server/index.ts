import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import express, { type Express } from "express";
import type { Pool } from "pg";
import {
  buildConfigStatus,
  config as defaultConfig,
  configWarnings,
  logger as defaultLogger,
  type AppConfig,
  type Logger,
} from "./config/index.ts";
import {
  createDatabasePool,
  DataQualityEventsRepository,
  runGatewayMigrations,
} from "./database/index.ts";
import {
  apiNotFoundMiddleware,
  createApiRouter,
  createCronAuthMiddleware,
  createErrorMiddleware,
  fail,
  httpStatusForError,
  ok,
  utcNow,
} from "./api/index.ts";
import { createReviewRouter } from "./api/reviewRouter.ts";
import {
  CreditBudgetManager,
  MarketDataManager,
  MarketIngestionService,
  OandaProvider,
  ProviderRequestError,
  TwelveDataProvider,
  type MarketDataProvider,
} from "./market_data/index.ts";
import { ContextService } from "./context/index.ts";
import { OandaDemoTrader } from "./execution/oandaDemoTrader.ts";
import { MlServiceClient } from "./ml_client/index.ts";
import {
  GatewayWebSocketServer,
  OandaPricingStream,
} from "./websocket/index.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, "..");
const MIGRATIONS_DIR = path.resolve(PROJECT_ROOT, "migrations", "gateway");
const DIST_DIR = path.resolve(PROJECT_ROOT, "dist");

export interface GatewayAppOptions {
  config?: AppConfig;
  pool?: Pool | null;
  logger?: Logger;
  startedAtMs?: number;
  providers?: {
    oanda?: MarketDataProvider;
    twelvedata?: MarketDataProvider;
  };
  mlClient?: MlServiceClient;
  contextService?: ContextService;
}

export function createGatewayApp(options: GatewayAppOptions = {}): {
  app: Express;
  pool: Pool | null;
  marketManager: MarketDataManager;
  ingestionService: MarketIngestionService;
  wsServer: GatewayWebSocketServer;
  oandaStream: OandaPricingStream;
  mlClient: MlServiceClient;
  contextService: ContextService;
  demoTrader: OandaDemoTrader;
} {
  const cfg = options.config ?? defaultConfig;
  const log = options.logger ?? defaultLogger;
  const pool =
    options.pool !== undefined ? options.pool : createDatabasePool(cfg, log);
  const configStatus = buildConfigStatus(cfg);
  const startedAtMs = options.startedAtMs ?? Date.now();

  const budget = new CreditBudgetManager(cfg, pool);
  const oandaProvider =
    options.providers?.oanda ?? new OandaProvider(cfg, budget, log);
  const twelveDataProvider =
    options.providers?.twelvedata ?? new TwelveDataProvider(cfg, budget, log);

  const marketManager = new MarketDataManager(
    cfg,
    {
      oanda: oandaProvider,
      twelvedata: twelveDataProvider,
    },
    log,
    {
      onProviderError: async (provider, message) => {
        if (!pool) return;
        try {
          await new DataQualityEventsRepository(pool).logEvent({
            event_type: "PROVIDER_ERROR",
            details: { provider, message: log.redact(message) },
          });
        } catch {
          // Non-fatal
        }
      },
      onProviderFailover: async (from, to, reason) => {
        if (!pool) return;
        try {
          await new DataQualityEventsRepository(pool).logEvent({
            event_type: "PROVIDER_FAILOVER",
            details: { from, to, reason: log.redact(reason) },
          });
        } catch {
          // Non-fatal
        }
      },
    }
  );

  const ingestionService = new MarketIngestionService(
    cfg,
    pool,
    marketManager,
    budget,
    log
  );

  const mlClient = options.mlClient ?? new MlServiceClient(cfg, log);
  const contextService =
    options.contextService ?? new ContextService(cfg, pool, log);
  const demoTrader = new OandaDemoTrader(cfg, pool, log, contextService);
  ingestionService.setContextService(contextService);

  const app = express();
  app.disable("x-powered-by");
  app.set("trust proxy", 1);

  app.use(express.json({ limit: "256kb" }));

  // External Cloud Scheduler tick endpoint (protected by X-Cron-Secret)
  const requireCron = createCronAuthMiddleware(cfg);
  app.post("/internal/cron/tick", requireCron, async (_req, res, next) => {
    try {
      const result = await ingestionService.runTick();
      res.json(
        ok(result, {
          data_status: result.data_status,
          source: "gateway:cron",
          as_of: utcNow(),
          generated_at: utcNow(),
          notes: [],
        })
      );
    } catch (err) {
      if (err instanceof ProviderRequestError) {
        res.status(httpStatusForError(err.code)).json(
          fail(err.code, log.redact(err.message), {
            retryable: err.retryable,
            meta: {
              data_status: await ingestionService.computeCurrentDataStatus(),
              source: err.provider,
            },
          })
        );
        return;
      }
      next(err);
    }
  });

  // Mount 3-Decision AI Review & Phone Alerts router (read-only / advisory, isolated from live AURUM)
  app.use(
    "/api/review",
    createReviewRouter(log, cfg.ML_SERVICE_URL, cfg.ML_SERVICE_TOKEN)
  );

  // Mount REST API under /api
  app.use(
    "/api",
    createApiRouter({
      config: cfg,
      configStatus,
      pool,
      logger: log,
      startedAtMs,
      marketManager,
      ingestionService,
      mlClient,
      contextService,
      demoTrader,
    })
  );

  const wsServer = new GatewayWebSocketServer(cfg, ingestionService, log);
  ingestionService.setEventHook({
    onPriceUpdate: (payload) => {
      wsServer.broadcastPrice(payload);
      void demoTrader.manageOpenTradesPartialTpAndBreakeven(payload.bid, payload.ask);
    },
    onCandleClosed: (timeframe, candle) => {
      wsServer.broadcastCandleClosed(timeframe, candle);
      if (timeframe === "15min") {
        // Audited 6-System Pure Rule-Based Engine (Gold + EUR/USD, Max 1 Open Trade, alerts ONLY when a trade is made)
        void demoTrader.checkAndExecuteLatest();
      }
    },
    onStatusChange: (status) => wsServer.broadcastStatus(status),
    onAnalysisUpdated: (asOfCandle) => {
      mlClient.clearCache();
      wsServer.broadcastAnalysisUpdated(asOfCandle);
    },
  });

  const oandaStream = new OandaPricingStream(
    cfg,
    ingestionService,
    log,
    (livePayload) => {
      wsServer.broadcastPrice(livePayload);
      void demoTrader.manageOpenTradesPartialTpAndBreakeven(livePayload.bid, livePayload.ask);
    },
    (multiTick) => {
      demoTrader.ingestStreamTick(multiTick);
      wsServer.broadcastMultiPrice(multiTick);
    }
  );

  // Unknown /api/* routes always return a structured JSON envelope
  app.use("/api", apiNotFoundMiddleware);
  app.use(createErrorMiddleware(log));

  return {
    app,
    pool,
    marketManager,
    ingestionService,
    wsServer,
    oandaStream,
    mlClient,
    contextService,
    demoTrader,
  };
}

async function startServer(): Promise<void> {
  const startedAtMs = Date.now();
  // Zero-Supabase mode: pass pool=null so the 7-System Rule Engine uses OANDA Practice + local JSON only (0 GB Supabase Egress!)
  const { app, pool, ingestionService, wsServer, oandaStream, demoTrader } =
    createGatewayApp({
      config: defaultConfig,
      pool: null,
      logger: defaultLogger,
      startedAtMs,
    });

  for (const warning of configWarnings) {
    defaultLogger.warn("Configuration warning", { warning });
  }

  defaultLogger.info(
    "Zero-Supabase mode active: 15s Supabase candle poller disabled (0 MB/day Supabase egress). Using OANDA Practice + local JSON."
  );

  // Lightweight 15-minute rule-scan clock (fires ~12s after every :00, :15, :30, :45 UTC candle close)
  let lastRuleSlotKey = "";
  const ruleClockTimer = setInterval(() => {
    const now = new Date();
    const min = now.getUTCMinutes();
    const sec = now.getUTCSeconds();
    if (min % 15 === 0 && sec >= 12) {
      const slotKey = `${now.getUTCFullYear()}-${now.getUTCMonth()}-${now.getUTCDate()}-${now.getUTCHours()}-${min}`;
      if (slotKey !== lastRuleSlotKey) {
        lastRuleSlotKey = slotKey;
        void demoTrader.checkAndExecuteLatest().then((res) => {
          defaultLogger.info("15m 7-System rule scan completed", {
            slotKey,
            executed: res.executed,
            status: res.status,
            reason: res.reason,
          });
        });
      }
    }
  }, 10_000);

  // Start OANDA HTTP pricing stream (direct OANDA <-> local gateway, zero Supabase egress!)
  oandaStream.start();

  // Attach frontend serving: Vite dev middleware in non-production, built dist/ in production
  if (defaultConfig.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      root: PROJECT_ROOT,
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(DIST_DIR, { index: false }));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(DIST_DIR, "index.html"));
    });
  }

  // Single shared HTTP server with WebSocket /ws attached on upgrade
  const httpServer = http.createServer(app);
  wsServer.attach(httpServer);
  const port = defaultConfig.PORT;

  httpServer.listen(port, "0.0.0.0", () => {
    defaultLogger.info("AURUM Gateway listening", {
      port,
      env: defaultConfig.NODE_ENV,
      version: defaultConfig.APP_VERSION,
      provider: defaultConfig.MARKET_DATA_PROVIDER,
      scheduler_mode: "rule_15m_zero_supabase",
      oanda_stream_enabled: defaultConfig.OANDA_STREAM_ENABLED,
      ws_path: "/ws",
    });
  });

  const shutdown = async (signal: string) => {
    defaultLogger.info("Shutting down AURUM Gateway", { signal });
    clearInterval(ruleClockTimer);
    oandaStream.stop();
    ingestionService.stopScheduler();
    await wsServer.close().catch(() => undefined);
    httpServer.close();
    if (pool) {
      await pool.end().catch(() => undefined);
    }
    process.exit(0);
  };

  process.on("SIGTERM", () => void shutdown("SIGTERM"));
  process.on("SIGINT", () => void shutdown("SIGINT"));
}

const isDirectExecution =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectExecution) {
  void startServer();
}
