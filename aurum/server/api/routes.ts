import { Router, type Request, type Response } from "express";
import type { Pool } from "pg";
import { z } from "zod";
import type {
  ConfigStatus,
  DataQualityEventType,
  EconomicEventImpact,
  HealthPayload,
  Horizon,
  StoredTimeframe,
  Timeframe,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import type { ContextService } from "../context/index.ts";
import { checkDatabaseHealth } from "../database/repositories.ts";
import { runDiagnosticsSelfTest } from "../diagnostics/selftest.ts";
import type { CapitalDemoTrader } from "../execution/capitalDemoTrader.ts";
import type { OandaDemoTrader } from "../execution/oandaDemoTrader.ts";
import type { MarketIngestionService } from "../market_data/ingestion.ts";
import type { MarketDataManager } from "../market_data/manager.ts";
import { ProviderRequestError } from "../market_data/provider.ts";
import { computeSoakReport } from "../market_data/soakReport.ts";
import { MlClientError, type MlServiceClient } from "../ml_client/index.ts";
import { fail, httpStatusForError, ok, utcNow } from "./envelope.ts";
import {
  createAdminAuthMiddleware,
  validateSymbolMiddleware,
} from "./middleware.ts";

export interface ApiRouterDeps {
  config: AppConfig;
  configStatus: ConfigStatus;
  pool: Pool | null;
  logger: Logger;
  startedAtMs: number;
  marketManager: MarketDataManager;
  ingestionService: MarketIngestionService;
  mlClient: MlServiceClient;
  contextService: ContextService;
  demoTrader?: CapitalDemoTrader | OandaDemoTrader;
}

const isoDateParam = z
  .string()
  .optional()
  .transform((v, ctx) => {
    if (!v) return undefined;
    const d = new Date(v);
    if (Number.isNaN(d.getTime())) {
      ctx.addIssue({
        code: "custom",
        message: `Invalid UTC ISO timestamp "${v}".`,
      });
      return z.NEVER;
    }
    return d;
  });

const candlesQuerySchema = z.object({
  timeframe: z
    .enum(["15min", "1h", "4h", "1d"])
    .optional()
    .default("15min"),
  limit: z.coerce.number().int().min(1).max(2000).optional().default(200),
  before: isoDateParam,
  after: isoDateParam,
  include_forming: z
    .enum(["true", "false"])
    .optional()
    .default("false")
    .transform((v) => v === "true"),
});

const historyQuerySchema = z.object({
  timeframe: z.enum(["15min", "1d"]).optional().default("15min"),
  start: isoDateParam,
  end: isoDateParam,
  cursor: isoDateParam,
  page_size: z.coerce.number().int().min(1).max(5000).optional().default(500),
});

const DATA_QUALITY_TYPES = [
  "MISSING_CANDLE",
  "REJECTED_CANDLE",
  "DUPLICATE_CANDLE",
  "REVISION",
  "SUSPECT_MOVE",
  "STALE_DATA",
  "PROVIDER_ERROR",
  "PROVIDER_FAILOVER",
] as const;

const dataQualityQuerySchema = z.object({
  limit: z.coerce.number().int().min(1).max(500).optional().default(100),
  type: z.enum(DATA_QUALITY_TYPES).optional(),
});

const backfillBodySchema = z
  .object({
    timeframes: z.array(z.enum(["15min", "1d"])).min(1).optional(),
    years15m: z.coerce.number().int().min(1).max(10).optional(),
    years1d: z.coerce.number().int().min(1).max(10).optional(),
  })
  .optional()
  .default({});

const gapRepairBodySchema = z
  .object({
    from: isoDateParam,
    to: isoDateParam,
    max_windows: z.coerce.number().int().min(1).max(100).optional(),
  })
  .optional()
  .default({ from: undefined, to: undefined });

const soakReportQuerySchema = z.object({
  hours: z.coerce.number().int().min(1).max(720).optional().default(48),
});

const analysisTfQuerySchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]).optional().default("15min"),
});

const analysisHorizonQuerySchema = z.object({
  timeframe: z.enum(["15min", "1h"]).optional().default("15min"),
});

const analysisSeriesQuerySchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]).optional().default("15min"),
  names: z.string().trim().min(1).max(400).optional(),
  start: isoDateParam,
  end: isoDateParam,
  limit: z.coerce.number().int().min(1).max(2000).optional().default(300),
});

const analysisRangeQuerySchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]).optional().default("15min"),
  start: isoDateParam,
  end: isoDateParam,
});

const calendarQuerySchema = z.object({
  from: isoDateParam,
  to: isoDateParam,
  impact: z.enum(["high", "medium", "low"]).optional(),
});

export function createApiRouter(deps: ApiRouterDeps): Router {
  const router = Router();
  const {
    config,
    configStatus,
    pool,
    logger,
    startedAtMs,
    marketManager,
    ingestionService,
    mlClient,
    contextService,
  } = deps;

  const requireAdmin = createAdminAuthMiddleware(config);

  async function sendMlError(res: Response, err: MlClientError): Promise<void> {
    res.status(httpStatusForError(err.code)).json(
      fail(err.code, logger.redact(err.message), {
        retryable: err.retryable,
        meta: {
          data_status:
            err.code === "NOT_CONFIGURED" ? "NOT_CONFIGURED" : "UNAVAILABLE",
          source: "ml-service",
        },
      })
    );
  }

  // GET /api/market/health (extended additively with provider + ml_service summary)
  router.get("/market/health", async (_req: Request, res: Response, next) => {
    try {
      const [database, dataStatus, mlService] = await Promise.all([
        checkDatabaseHealth(pool, logger.redact),
        ingestionService.computeCurrentDataStatus(),
        mlClient.getHealthSummary(),
      ]);
      const serverTime = utcNow();
      const uptimeSeconds = Math.max(
        0,
        Math.floor((Date.now() - startedAtMs) / 1000)
      );
      const managerState = marketManager.getState();

      const payload: HealthPayload = {
        service: "gateway",
        version: config.APP_VERSION,
        uptime_s: uptimeSeconds,
        server_time: serverTime,
        database,
        config: configStatus,
        provider: {
          active: managerState.active_provider,
          configured: managerState.configured,
          circuit_state: managerState.circuit_state,
          last_success_at: managerState.last_success_at,
        },
        ml_service: mlService,
      };

      const notes: string[] = [];
      if (database.status === "NOT_CONFIGURED") {
        notes.push("DATABASE_URL is not configured.");
      }
      if (!managerState.configured) {
        notes.push("No market data provider credentials configured.");
      }
      if (!mlService.configured) {
        notes.push("ML_SERVICE_TOKEN is not configured.");
      }

      res.json(
        ok(payload, {
          data_status: dataStatus,
          source: "gateway",
          as_of: serverTime,
          generated_at: serverTime,
          notes,
        })
      );
    } catch (err) {
      next(err);
    }
  });

  // GET /api/system/config-status
  router.get(
    "/system/config-status",
    async (_req: Request, res: Response, next) => {
      try {
        const now = utcNow();
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(configStatus, {
            data_status: dataStatus,
            source: "gateway",
            as_of: now,
            generated_at: now,
            notes: [
              "Boolean readiness flags only. Secrets are never exposed to clients.",
            ],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/market/price
  router.get(
    "/market/price",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const result = await ingestionService.getMarketPrice();
        res.json(
          ok(result.data, {
            data_status: result.dataStatus,
            source: result.source,
            as_of: result.asOf,
            generated_at: utcNow(),
            notes: result.notes,
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/market/candles
  router.get(
    "/market/candles",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = candlesQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              {
                retryable: false,
                meta: {
                  data_status: await ingestionService.computeCurrentDataStatus(),
                  source: "gateway",
                },
              }
            )
          );
          return;
        }

        const result = await ingestionService.getCandles({
          timeframe: parsed.data.timeframe as Timeframe,
          limit: parsed.data.limit,
          before: parsed.data.before,
          after: parsed.data.after,
          includeForming: parsed.data.include_forming,
        });

        const lastBar = result.data.candles[result.data.candles.length - 1];
        res.json(
          ok(result.data, {
            data_status: result.dataStatus,
            source: marketManager.getActiveProviderName(),
            as_of: lastBar?.timestamp ?? utcNow(),
            generated_at: utcNow(),
            notes: result.notes,
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/market/history
  router.get(
    "/market/history",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = historyQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              {
                retryable: false,
                meta: {
                  data_status: await ingestionService.computeCurrentDataStatus(),
                  source: "gateway",
                },
              }
            )
          );
          return;
        }

        const result = await ingestionService.getHistory({
          timeframe: parsed.data.timeframe as StoredTimeframe,
          start: parsed.data.start,
          end: parsed.data.end,
          pageSize: parsed.data.page_size,
          cursor: parsed.data.cursor,
        });

        res.json(
          ok(result.data, {
            data_status: result.dataStatus,
            source: "gateway",
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: result.notes,
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/market/status
  router.get(
    "/market/status",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const status = await ingestionService.getMarketStatus();
        res.json(
          ok(status, {
            data_status: status.data_status,
            source: status.active_provider,
            as_of: status.last_success_at ?? status.server_time,
            generated_at: status.server_time,
            notes: status.fallback_active
              ? ["Fallback provider is currently active."]
              : [],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/market/data-quality
  router.get(
    "/market/data-quality",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = dataQualityQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }

        const dataStatus = await ingestionService.computeCurrentDataStatus();
        const result = await ingestionService.getDataQualityEvents({
          limit: parsed.data.limit,
          type: parsed.data.type as DataQualityEventType | undefined,
        });

        res.json(
          ok(result, {
            data_status: dataStatus,
            source: "gateway",
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: pool
              ? []
              : ["DATABASE_URL is not configured; zero persisted data quality events."],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // POST /api/admin/backfill (X-Admin-Token)
  router.post(
    "/admin/backfill",
    requireAdmin,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = backfillBodySchema.safeParse(req.body);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }

        const result = await ingestionService.startBackfill({
          timeframes: parsed.data.timeframes,
          years15m: parsed.data.years15m,
          years1d: parsed.data.years1d,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();

        if (!result.started && result.status.state === "FAILED") {
          res.status(httpStatusForError("NOT_CONFIGURED")).json(
            fail(
              "NOT_CONFIGURED",
              result.status.error ?? "Backfill prerequisites not met.",
              {
                retryable: false,
                meta: { data_status: dataStatus, source: "gateway:admin" },
              }
            )
          );
          return;
        }

        res.status(result.started ? 202 : 200).json(
          ok(result, {
            data_status: dataStatus,
            source: "gateway:admin",
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: result.started
              ? ["Backfill started asynchronously. Monitor progress via GET /api/market/status."]
              : ["Backfill is already running."],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // POST /api/admin/gap-repair (X-Admin-Token)
  router.post(
    "/admin/gap-repair",
    requireAdmin,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = gapRepairBodySchema.safeParse(req.body);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }

        const result = await ingestionService.repairGaps({
          from: parsed.data.from,
          to: parsed.data.to,
          maxWindows: parsed.data.max_windows,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();

        res.json(
          ok(result, {
            data_status: dataStatus,
            source: "gateway:admin",
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // POST /api/admin/poll-now (X-Admin-Token)
  router.post(
    "/admin/poll-now",
    requireAdmin,
    async (_req: Request, res: Response, next) => {
      try {
        const tick = await ingestionService.runTick({
          force: true,
          kind: "poll",
        });

        if (!tick.executed && tick.skipped_reason === "NOT_CONFIGURED") {
          res.status(httpStatusForError("NOT_CONFIGURED")).json(
            fail(
              "NOT_CONFIGURED",
              "No market data provider is configured on the gateway.",
              {
                retryable: false,
                meta: { data_status: "NOT_CONFIGURED", source: "gateway:admin" },
              }
            )
          );
          return;
        }

        res.json(
          ok(tick, {
            data_status: tick.data_status,
            source: marketManager.getActiveProviderName(),
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof ProviderRequestError) {
          res.status(httpStatusForError(err.code)).json(
            fail(err.code, logger.redact(err.message), {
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
    }
  );

  // GET /api/admin/soak-report?hours=48 (X-Admin-Token)
  router.get(
    "/admin/soak-report",
    requireAdmin,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = soakReportQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }

        const dataStatus = await ingestionService.computeCurrentDataStatus();
        const report = await computeSoakReport({
          pool,
          windowHours: parsed.data.hours,
          activeProvider: marketManager.getActiveProviderName(),
          dataStatus,
        });

        res.json(
          ok(report, {
            data_status: dataStatus,
            source: "gateway:admin",
            as_of: report.to,
            generated_at: utcNow(),
            notes: pool
              ? []
              : [
                  "DATABASE_URL is not configured; soak report reflects zero stored rows.",
                ],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // =========================================================================
  // ML SERVICE PROXY ROUTES (Steps 6 & 8 — X-Service-Token authenticated)
  // =========================================================================

  // GET /api/ml/health -> ml-service /v1/health
  router.get(
    "/ml/health",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const data = await mlClient.getHealth();
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        const now = utcNow();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: now,
            generated_at: now,
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/indicators/latest?timeframe=15min|1h|4h|1d
  router.get(
    "/analysis/indicators/latest",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisTfQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const tf = parsed.data.timeframe as Timeframe;
        const latestTs = await ingestionService.getLatestCandleTimestamp(
          tf === "1d" ? "1d" : "15min"
        );
        const data = await mlClient.getIndicatorsLatest(tf, latestTs);
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: data.as_of_candle ?? utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/indicators/series?timeframe=&names=&start=&end=&limit=
  router.get(
    "/analysis/indicators/series",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisSeriesQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const tf = parsed.data.timeframe as Timeframe;
        const latestTs = await ingestionService.getLatestCandleTimestamp(
          tf === "1d" ? "1d" : "15min"
        );
        const data = await mlClient.getIndicatorsSeries({
          timeframe: tf,
          names: parsed.data.names,
          start: parsed.data.start?.toISOString(),
          end: parsed.data.end?.toISOString(),
          limit: parsed.data.limit,
          latestCandleTs: latestTs,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        const lastPt = data.points[data.points.length - 1];
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: lastPt?.timestamp ?? utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/catalog
  router.get(
    "/analysis/catalog",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const data = await mlClient.getIndicatorCatalog();
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        const now = utcNow();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: now,
            generated_at: now,
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/snapshot?timeframe=15min|1h
  router.get(
    "/analysis/snapshot",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisHorizonQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const horizon = parsed.data.timeframe as Horizon;
        const latestTs = await ingestionService.getLatestCandleTimestamp("15min");
        const data = await mlClient.getSnapshot(horizon, latestTs);
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: data.as_of_candle ?? utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/patterns?timeframe=&start=&end=
  router.get(
    "/analysis/patterns",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisRangeQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const tf = parsed.data.timeframe as Timeframe;
        const latestTs = await ingestionService.getLatestCandleTimestamp(
          tf === "1d" ? "1d" : "15min"
        );
        const data = await mlClient.getPatterns({
          timeframe: tf,
          start: parsed.data.start?.toISOString(),
          end: parsed.data.end?.toISOString(),
          latestCandleTs: latestTs,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/levels?timeframe=
  router.get(
    "/analysis/levels",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisTfQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const tf = parsed.data.timeframe as Timeframe;
        const latestTs = await ingestionService.getLatestCandleTimestamp(
          tf === "1d" ? "1d" : "15min"
        );
        const data = await mlClient.getLevels(tf, latestTs);
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: data.as_of_candle ?? utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/structure?timeframe=&start=&end=
  router.get(
    "/analysis/structure",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisRangeQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const tf = parsed.data.timeframe as Timeframe;
        const latestTs = await ingestionService.getLatestCandleTimestamp(
          tf === "1d" ? "1d" : "15min"
        );
        const data = await mlClient.getStructure({
          timeframe: tf,
          start: parsed.data.start?.toISOString(),
          end: parsed.data.end?.toISOString(),
          latestCandleTs: latestTs,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: data.as_of_candle ?? utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/regime?timeframe=&start=&end=
  router.get(
    "/analysis/regime",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = analysisRangeQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }
        const tf = parsed.data.timeframe as Timeframe;
        const latestTs = await ingestionService.getLatestCandleTimestamp(
          tf === "1d" ? "1d" : "15min"
        );
        const data = await mlClient.getRegimeSeries({
          timeframe: tf,
          start: parsed.data.start?.toISOString(),
          end: parsed.data.end?.toISOString(),
          latestCandleTs: latestTs,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // GET /api/analysis/mtf (returns all 4 timeframes: 15min, 1h, 4h, 1d)
  router.get(
    "/analysis/mtf",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const latestTs = await ingestionService.getLatestCandleTimestamp("15min");
        const data = await mlClient.getMtf(latestTs);
        const dataStatus = await ingestionService.computeCurrentDataStatus();
        res.json(
          ok(data, {
            data_status: dataStatus,
            source: "ml-service",
            as_of: data.as_of_candle ?? utcNow(),
            generated_at: utcNow(),
            notes: [],
          })
        );
      } catch (err) {
        if (err instanceof MlClientError) {
          await sendMlError(res, err);
          return;
        }
        next(err);
      }
    }
  );

  // =========================================================================
  // MACRO & ECONOMIC CONTEXT ROUTES (Step 9 — Finnhub + FRED)
  // =========================================================================

  // GET /api/context/event-risk
  router.get(
    "/context/event-risk",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const status = contextService.getStatus();
        const data = await contextService.getEventRisk();
        const now = utcNow();
        const notes: string[] = [];
        if (status.finnhub.status === "NOT_CONFIGURED") {
          notes.push("FINNHUB_API_KEY is not configured; economic calendar events unavailable.");
        } else if (status.finnhub.status === "UNAVAILABLE" && status.finnhub.error) {
          notes.push(status.finnhub.error);
        }

        res.json(
          ok(data, {
            data_status:
              status.finnhub.status === "OK"
                ? "LIVE"
                : status.finnhub.status === "NOT_CONFIGURED"
                  ? "NOT_CONFIGURED"
                  : "UNAVAILABLE",
            source: "finnhub",
            as_of: status.finnhub.last_fetch_at ?? now,
            generated_at: now,
            notes,
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/context/calendar?from=&to=&impact=
  router.get(
    "/context/calendar",
    validateSymbolMiddleware,
    async (req: Request, res: Response, next) => {
      try {
        const parsed = calendarQuerySchema.safeParse(req.query);
        if (!parsed.success) {
          res.status(httpStatusForError("VALIDATION_ERROR")).json(
            fail(
              "VALIDATION_ERROR",
              parsed.error.issues.map((i) => i.message).join("; "),
              { retryable: false }
            )
          );
          return;
        }

        const status = contextService.getStatus();
        const data = await contextService.getCalendar({
          from: parsed.data.from,
          to: parsed.data.to,
          impact: parsed.data.impact as EconomicEventImpact | undefined,
        });
        const now = utcNow();
        const notes: string[] = [];
        if (status.finnhub.status === "NOT_CONFIGURED") {
          notes.push("FINNHUB_API_KEY is not configured.");
        } else if (status.finnhub.status === "UNAVAILABLE" && status.finnhub.error) {
          notes.push(status.finnhub.error);
        }

        res.json(
          ok(data, {
            data_status:
              status.finnhub.status === "OK"
                ? "LIVE"
                : status.finnhub.status === "NOT_CONFIGURED"
                  ? "NOT_CONFIGURED"
                  : "UNAVAILABLE",
            source: "finnhub",
            as_of: status.finnhub.last_fetch_at ?? now,
            generated_at: now,
            notes,
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/context/macro
  router.get(
    "/context/macro",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const status = contextService.getStatus();
        const data = await contextService.getMacro();
        const now = utcNow();
        const notes: string[] = [
          "DTWEXBGS is the Federal Reserve Trade-Weighted Broad US Dollar Index (daily), not intraday ICE DXY.",
        ];
        if (status.fred.status === "NOT_CONFIGURED") {
          notes.push("FRED_API_KEY is not configured.");
        } else if (status.fred.status === "UNAVAILABLE" && status.fred.error) {
          notes.push(status.fred.error);
        }

        res.json(
          ok(data, {
            data_status:
              status.fred.status === "OK"
                ? "DELAYED"
                : status.fred.status === "NOT_CONFIGURED"
                  ? "NOT_CONFIGURED"
                  : "UNAVAILABLE",
            source: "fred",
            as_of: data.as_of ?? status.fred.last_fetch_at ?? now,
            generated_at: now,
            notes,
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // GET /api/context/status
  router.get(
    "/context/status",
    validateSymbolMiddleware,
    async (_req: Request, res: Response, next) => {
      try {
        const data = contextService.getStatus();
        const now = utcNow();
        const anyOk = data.finnhub.status === "OK" || data.fred.status === "OK";
        const allNotConfigured =
          data.finnhub.status === "NOT_CONFIGURED" &&
          data.fred.status === "NOT_CONFIGURED";

        res.json(
          ok(data, {
            data_status: anyOk
              ? "LIVE"
              : allNotConfigured
                ? "NOT_CONFIGURED"
                : "UNAVAILABLE",
            source: "gateway:context",
            as_of: now,
            generated_at: now,
            notes: [],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  // ============================================================
  // Step 14 — Live Dual-Horizon ML Predictions Proxies
  // ============================================================
  const proxyMlJson = async (
    req: Request,
    res: Response,
    mlPath: string,
    method: "GET" | "POST" = "GET",
    timeoutMs = 15_000
  ): Promise<void> => {
    const baseUrl = (config.ML_SERVICE_URL || "").trim().replace(/\/+$/, "");
    const token = (config.ML_SERVICE_TOKEN || "").trim();
    if (!baseUrl || !token) {
      res.status(503).json(
        fail("NOT_CONFIGURED", "ML_SERVICE_URL or ML_SERVICE_TOKEN is not configured.", {
          retryable: false,
        })
      );
      return;
    }
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(req.query)) {
      if (typeof v === "string" && v.trim() !== "") qs.set(k, v);
    }
    const url = `${baseUrl}${mlPath}${qs.toString() ? `?${qs.toString()}` : ""}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const upstream = await fetch(url, {
        method,
        headers: { "X-Service-Token": token, Accept: "application/json" },
        signal: controller.signal,
      });
      const body = await upstream.json();
      res.status(upstream.status).json(body);
    } catch (err) {
      res.status(503).json(
        fail(
          "UNAVAILABLE",
          err instanceof Error ? logger.redact(err.message) : "ML service unavailable",
          { retryable: true }
        )
      );
    } finally {
      clearTimeout(timer);
    }
  };

  router.get("/predictions/latest", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/predictions/latest", "GET");
  });
  router.get("/predictions/4h", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/predictions/4h", "GET");
  });
  router.post("/predictions/run", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/predictions/run", "POST");
  });
  router.get("/predictions/history", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/predictions/history", "GET");
  });
  router.get("/predictions/stats", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/predictions/stats", "GET");
  });
  router.get("/predictions/models", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/models", "GET");
  });
  router.post("/models/reload", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/models/reload", "POST");
  });

  // ============================================================
  // Step 15 & 16 — Backtesting & Daily Challenger Retrainer Proxies
  // ============================================================
  router.post("/backtest/run", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/backtest/run", "POST", 90_000);
  });
  router.get("/backtest/history", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/backtest/history", "GET");
  });
  router.get("/retrain/status", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/retrain/status", "GET");
  });
  router.post("/retrain/trigger", validateSymbolMiddleware, (req, res) => {
    void proxyMlJson(req, res, "/v1/retrain/trigger", "POST");
  });

  // ============================================================
  // OANDA Practice (Demo) Auto-Execution Endpoints
  // ============================================================
  router.get("/execution/status", async (_req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const status = await deps.demoTrader.getStatus();
    const now = utcNow();
    res.json(
      ok(status, {
        data_status: status.configured ? "LIVE" : "NOT_CONFIGURED",
        source: "oanda:practice",
        as_of: now,
        generated_at: now,
        notes: ["Strictly locked to OANDA Practice (Demo) environment."],
      })
    );
  });

  // Legacy coupled endpoint disabled so old tabs cannot bypass expected_version or re-arm during risk change
  router.post("/execution/config", (_req, res) => {
    res.status(410).json(
      fail(
        "VALIDATION_ERROR",
        "Deprecated endpoint. Refresh your browser tab (use /api/execution/arm, /api/execution/pause, or PATCH /api/execution/risk).",
        { retryable: false }
      )
    );
  });

  const handleCloseAllRoute = async (_req: Request, res: Response) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    try {
      const result = await deps.demoTrader.closeOpenGoldPosition();
      const now = utcNow();
      res.json(
        ok(result, {
          data_status: "LIVE",
          source: "oanda:practice",
          as_of: now,
          generated_at: now,
          notes: [],
        })
      );
    } catch (err) {
      res.status(500).json(
        fail("INTERNAL", err instanceof Error ? logger.redact(err.message) : "Close failed", { retryable: true })
      );
    }
  };

  router.post("/execution/close", handleCloseAllRoute);
  router.post("/execution/close-position", handleCloseAllRoute);

  router.get("/execution/rule-overview", async (_req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const overview = await deps.demoTrader.getMultiPairOverview();
    const now = utcNow();
    res.json(
      ok(overview, {
        data_status: overview.configured ? "LIVE" : "NOT_CONFIGURED",
        source: "oanda:practice",
        as_of: now,
        generated_at: now,
        notes: [],
      })
    );
  });

  // Safe separate intent endpoints (prevent stale tab from re-arming during risk change!)
  router.post("/execution/arm", async (req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const expected = typeof req.body?.expected_version === "number" ? req.body.expected_version : undefined;
    const result = await deps.demoTrader.armAutoTrade(expected);
    const now = utcNow();
    if (!result.ok) {
      const code = result.status === 409 ? "VALIDATION_ERROR" : "UNAVAILABLE";
      res.status(result.status).json(fail(code, result.error || "Failed to arm auto-trade.", { retryable: result.status !== 409 }));
      return;
    }
    res.json(ok(result, { data_status: "LIVE", source: "oanda:practice", as_of: now, generated_at: now, notes: [] }));
  });

  router.post("/execution/pause", (_req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const result = deps.demoTrader.pauseAutoTrade();
    const now = utcNow();
    res.json(ok(result, { data_status: "LIVE", source: "oanda:practice", as_of: now, generated_at: now, notes: [] }));
  });

  router.patch("/execution/risk", (req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const riskPct = Number(req.body?.risk_pct);
    const expected = typeof req.body?.expected_version === "number" ? req.body.expected_version : undefined;
    const result = deps.demoTrader.setRiskPctOnly(riskPct, expected);
    const now = utcNow();
    if (!result.ok) {
      res.status(result.status).json(fail("VALIDATION_ERROR", result.error || "Failed to update risk.", { retryable: false }));
      return;
    }
    res.json(ok(result, { data_status: "LIVE", source: "oanda:practice", as_of: now, generated_at: now, notes: [] }));
  });

  router.get("/execution/live-prices", async (_req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const result = await deps.demoTrader.getLivePrices();
    const now = utcNow();
    if (!result.ok) {
      res.status(502).json(fail("UNAVAILABLE", "Live broker prices unavailable.", { retryable: true }));
      return;
    }
    res.json(ok(result.prices, { data_status: "LIVE", source: "oanda:practice", as_of: now, generated_at: now, notes: [] }));
  });

  router.get("/execution/chart-candles", async (req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const symbol = String(req.query.symbol ?? "XAU_USD");
    const tf = String(req.query.tf ?? "1h");
    const result = await deps.demoTrader.getChartCandles(symbol, tf);
    const now = utcNow();
    if (!result.ok) {
      res.status(502).json(fail("UNAVAILABLE", result.error || "Failed to load candles.", { retryable: true }));
      return;
    }
    res.json(ok(result, { data_status: "LIVE", source: "oanda:practice", as_of: now, generated_at: now, notes: [] }));
  });

  router.get("/execution/chart-rules", async (req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const symbol = String(req.query.symbol ?? "XAU_USD");
    const result = await deps.demoTrader.getChartRuleHighlights(symbol);
    const now = utcNow();
    if (!result?.ok) {
      res.status(502).json(fail("UNAVAILABLE", result?.error || "Failed to scan rule highlights.", { retryable: true }));
      return;
    }
    res.json(ok(result, { data_status: "LIVE", source: "aurum:rule-scanner", as_of: now, generated_at: now, notes: [] }));
  });

  router.get("/execution/gold-ml-outlook", async (req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const force = req.query.refresh === "1" || req.query.refresh === "true";
    const result = await deps.demoTrader.getGoldMlOutlook(force);
    const now = utcNow();
    if (!result?.ok) {
      res.status(502).json(fail("UNAVAILABLE", result?.error || "Failed to load Gold ML outlook.", { retryable: true }));
      return;
    }
    res.json(
      ok(result, {
        data_status: "LIVE",
        source: "gold-ml-v2:wf18m",
        as_of: result.generated_at ?? now,
        generated_at: now,
        notes: ["Read-only human decision aid — does not place or veto auto-trades."],
      })
    );
  });

  router.post("/execution/check-now", async (_req, res) => {
    if (!deps.demoTrader) {
      res.status(503).json(fail("NOT_CONFIGURED", "Demo trader module not mounted.", { retryable: false }));
      return;
    }
    const result = await deps.demoTrader.checkAndExecuteLatest();
    const now = utcNow();
    res.json(
      ok(result, {
        data_status: "LIVE",
        source: "oanda:practice",
        as_of: now,
        generated_at: now,
        notes: [],
      })
    );
  });

  // POST /api/diagnostics/selftest (X-Admin-Token required)
  router.post(
    "/diagnostics/selftest",
    requireAdmin,
    async (_req: Request, res: Response, next) => {
      try {
        const result = await runDiagnosticsSelfTest({
          config,
          configStatus,
          pool,
          logger,
          marketManager,
          ingestionService,
          mlClient,
          contextService,
        });
        const dataStatus = await ingestionService.computeCurrentDataStatus();

        res.json(
          ok(result, {
            data_status: dataStatus,
            source: "gateway:diagnostics",
            as_of: result.executed_at,
            generated_at: utcNow(),
            notes: [
              "All database write tests execute inside rolled-back transactions (0 rows persisted).",
            ],
          })
        );
      } catch (err) {
        next(err);
      }
    }
  );

  return router;
}
