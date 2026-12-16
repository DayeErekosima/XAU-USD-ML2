import http from "node:http";
import type { AddressInfo } from "node:net";
import type { Pool, PoolClient } from "pg";
import { WebSocket } from "ws";
import { SYMBOL } from "../../shared/constants.ts";
import type {
  Candle,
  ConfigStatus,
  SelfTestCheckResult,
  SelfTestPayload,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import { computeEventRisk, type ContextService } from "../context/index.ts";
import { getAppliedMigrations } from "../database/migrations.ts";
import { aggregate15mToHtf } from "../market_data/aggregation.ts";
import { isMarketOpen, nyLocalToUtc } from "../market_data/calendar.ts";
import type { MarketIngestionService } from "../market_data/ingestion.ts";
import type { MarketDataManager } from "../market_data/manager.ts";
import type { MlServiceClient } from "../ml_client/index.ts";
import { GatewayWebSocketServer } from "../websocket/gatewayWs.ts";

interface PgLikeError {
  code?: string;
  constraint?: string;
  message?: string;
}

function asPgError(err: unknown): PgLikeError {
  if (typeof err === "object" && err !== null) {
    return err as PgLikeError;
  }
  return {};
}

function roundMs(startedAt: number): number {
  return Math.round((performance.now() - startedAt) * 100) / 100;
}

async function runCandleInsertRoundtripCheck(
  client: PoolClient,
  redact: (s: string) => string
): Promise<SelfTestCheckResult> {
  const start = performance.now();
  await client.query("BEGIN");
  try {
    // 1. Valid 15min candle aligned to :00 UTC
    await client.query(
      `INSERT INTO market_candles (
         symbol, timeframe, timestamp, open, high, low, close,
         spread_close, volume, volume_type, data_source
       ) VALUES ($1, '15min', '2025-01-06T12:00:00.000Z', 2640.50, 2645.25, 2639.10, 2644.00, 0.28, 1240, 'tick', 'oanda')`,
      [SYMBOL]
    );

    // 2. Valid 1d candle aligned to 17:00 America/New_York (22:00:00Z EST)
    await client.query(
      `INSERT INTO market_candles (
         symbol, timeframe, timestamp, open, high, low, close,
         spread_close, volume, volume_type, data_source
       ) VALUES ($1, '1d', '2025-01-06T22:00:00.000Z', 2635.00, 2652.00, 2630.00, 2648.50, 0.35, 84210, 'tick', 'oanda')`,
      [SYMBOL]
    );

    // 3. Duplicate (symbol, timeframe, timestamp) must fail with uq_candle (23505)
    let duplicateRejected = false;
    let duplicateConstraint = "";
    await client.query("SAVEPOINT sp_duplicate_candle");
    try {
      await client.query(
        `INSERT INTO market_candles (
           symbol, timeframe, timestamp, open, high, low, close,
           spread_close, volume, volume_type, data_source
         ) VALUES ($1, '15min', '2025-01-06T12:00:00.000Z', 2640.50, 2645.25, 2639.10, 2644.00, 0.28, 1240, 'tick', 'oanda')`,
        [SYMBOL]
      );
    } catch (err) {
      const pgErr = asPgError(err);
      if (pgErr.code === "23505") {
        duplicateRejected = true;
        duplicateConstraint = pgErr.constraint ?? "uq_candle";
      } else {
        throw err;
      }
    } finally {
      await client.query("ROLLBACK TO SAVEPOINT sp_duplicate_candle");
    }

    if (!duplicateRejected) {
      return {
        name: "candle_insert_roundtrip",
        status: "FAIL",
        duration_ms: roundMs(start),
        message: "Duplicate candle insert was not rejected by uq_candle.",
      };
    }

    return {
      name: "candle_insert_roundtrip",
      status: "PASS",
      duration_ms: roundMs(start),
      message:
        "15min and 1d inserts succeeded and duplicate uq_candle was rejected inside a rolled-back transaction.",
      details: {
        duplicate_constraint: duplicateConstraint,
        rolled_back: true,
      },
    };
  } catch (err) {
    const message =
      err instanceof Error ? redact(err.message) : "Candle roundtrip failed";
    return {
      name: "candle_insert_roundtrip",
      status: "FAIL",
      duration_ms: roundMs(start),
      message,
    };
  } finally {
    await client.query("ROLLBACK");
  }
}

async function runCandleInvalidConstraintCheck(
  client: PoolClient,
  redact: (s: string) => string
): Promise<SelfTestCheckResult> {
  const start = performance.now();
  await client.query("BEGIN");
  try {
    // 1. high < close must violate ck_high (23514)
    let invalidHighRejected = false;
    let highConstraint = "";
    await client.query("SAVEPOINT sp_invalid_high");
    try {
      await client.query(
        `INSERT INTO market_candles (
           symbol, timeframe, timestamp, open, high, low, close,
           spread_close, volume, volume_type, data_source
         ) VALUES ($1, '15min', '2025-01-06T12:15:00.000Z', 2640.00, 2641.00, 2639.00, 2645.00, null, null, 'none', 'oanda')`,
        [SYMBOL]
      );
    } catch (err) {
      const pgErr = asPgError(err);
      if (pgErr.code === "23514") {
        invalidHighRejected = true;
        highConstraint = pgErr.constraint ?? "ck_high";
      } else {
        throw err;
      }
    } finally {
      await client.query("ROLLBACK TO SAVEPOINT sp_invalid_high");
    }

    // 2. Unaligned timestamp (:07) must violate ck_aligned (23514)
    let unalignedRejected = false;
    let alignConstraint = "";
    await client.query("SAVEPOINT sp_unaligned_ts");
    try {
      await client.query(
        `INSERT INTO market_candles (
           symbol, timeframe, timestamp, open, high, low, close,
           spread_close, volume, volume_type, data_source
         ) VALUES ($1, '15min', '2025-01-06T12:07:00.000Z', 2640.00, 2646.00, 2639.00, 2645.00, null, null, 'none', 'oanda')`,
        [SYMBOL]
      );
    } catch (err) {
      const pgErr = asPgError(err);
      if (pgErr.code === "23514") {
        unalignedRejected = true;
        alignConstraint = pgErr.constraint ?? "ck_aligned";
      } else {
        throw err;
      }
    } finally {
      await client.query("ROLLBACK TO SAVEPOINT sp_unaligned_ts");
    }

    if (!invalidHighRejected || !unalignedRejected) {
      return {
        name: "candle_constraint_rejects_invalid",
        status: "FAIL",
        duration_ms: roundMs(start),
        message:
          "One or more invalid candle inserts were not rejected by PostgreSQL CHECK constraints.",
        details: {
          invalid_high_rejected: invalidHighRejected,
          unaligned_timestamp_rejected: unalignedRejected,
        },
      };
    }

    return {
      name: "candle_constraint_rejects_invalid",
      status: "PASS",
      duration_ms: roundMs(start),
      message:
        "Invalid OHLC (high < close) and unaligned timestamp (:07) were rejected inside a rolled-back transaction.",
      details: {
        high_constraint: highConstraint,
        align_constraint: alignConstraint,
        rolled_back: true,
      },
    };
  } catch (err) {
    const message =
      err instanceof Error ? redact(err.message) : "Constraint check failed";
    return {
      name: "candle_constraint_rejects_invalid",
      status: "FAIL",
      duration_ms: roundMs(start),
      message,
    };
  } finally {
    await client.query("ROLLBACK");
  }
}

function runCalendarDstSanityCheck(): SelfTestCheckResult {
  const start = performance.now();
  try {
    // Winter EST: 2025-01-06 17:00 NY == 22:00:00Z (daily break closed)
    const winterBreak = nyLocalToUtc(2025, 1, 6, 17, 0);
    // Summer EDT: 2025-07-07 17:00 NY == 21:00:00Z (daily break closed)
    const summerBreak = nyLocalToUtc(2025, 7, 7, 17, 0);
    // Sunday open 17:00 NY (open) vs Sunday 16:45 NY (closed)
    const sunOpen = nyLocalToUtc(2025, 3, 9, 17, 0); // DST spring-forward Sunday
    const sunClosed = nyLocalToUtc(2025, 3, 9, 16, 45);
    const satClosed = nyLocalToUtc(2025, 7, 5, 12, 0);

    const ok =
      winterBreak.getUTCHours() === 22 &&
      summerBreak.getUTCHours() === 21 &&
      !isMarketOpen(winterBreak) &&
      !isMarketOpen(summerBreak) &&
      isMarketOpen(sunOpen) &&
      !isMarketOpen(sunClosed) &&
      !isMarketOpen(satClosed);

    return {
      name: "calendar_dst_sanity",
      status: ok ? "PASS" : "FAIL",
      duration_ms: roundMs(start),
      message: ok
        ? "DST-safe America/New_York gold calendar verified across EST/EDT rollovers, daily break, and weekend closure."
        : "Gold trading calendar DST or break check failed.",
      details: {
        winter_1700_ny_utc: winterBreak.toISOString(),
        summer_1700_ny_utc: summerBreak.toISOString(),
        spring_dst_sun_open_utc: sunOpen.toISOString(),
      },
    };
  } catch (err) {
    return {
      name: "calendar_dst_sanity",
      status: "FAIL",
      duration_ms: roundMs(start),
      message: err instanceof Error ? err.message : "Calendar sanity check failed",
    };
  }
}

function runHtfAggregationSanityCheck(): SelfTestCheckResult {
  const start = performance.now();
  try {
    const syntheticBars: Candle[] = [
      {
        symbol: SYMBOL,
        timeframe: "15min",
        timestamp: "2025-01-06T08:00:00.000Z",
        open: 2640,
        high: 2644,
        low: 2639,
        close: 2642,
        spread_close: 0.25,
        volume: 100,
        volume_type: "tick",
        data_source: "oanda",
        is_complete: true,
      },
      {
        symbol: SYMBOL,
        timeframe: "15min",
        timestamp: "2025-01-06T08:15:00.000Z",
        open: 2642,
        high: 2648,
        low: 2641,
        close: 2646,
        spread_close: 0.26,
        volume: 120,
        volume_type: "tick",
        data_source: "oanda",
        is_complete: true,
      },
      {
        symbol: SYMBOL,
        timeframe: "15min",
        timestamp: "2025-01-06T08:30:00.000Z",
        open: 2646,
        high: 2647,
        low: 2638,
        close: 2640,
        spread_close: 0.24,
        volume: 150,
        volume_type: "tick",
        data_source: "oanda",
        is_complete: true,
      },
      {
        symbol: SYMBOL,
        timeframe: "15min",
        timestamp: "2025-01-06T08:45:00.000Z",
        open: 2640,
        high: 2645,
        low: 2639.5,
        close: 2644.5,
        spread_close: 0.22,
        volume: 130,
        volume_type: "tick",
        data_source: "oanda",
        is_complete: true,
      },
    ];

    const h1 = aggregate15mToHtf(
      syntheticBars,
      "1h",
      new Date("2025-01-06T09:00:00.000Z")
    );
    const bar = h1[0];
    const ok =
      h1.length === 1 &&
      bar !== undefined &&
      bar.timestamp === "2025-01-06T08:00:00.000Z" &&
      bar.open === 2640 &&
      bar.high === 2648 &&
      bar.low === 2638 &&
      bar.close === 2644.5 &&
      bar.volume === 500 &&
      bar.constituents === 4 &&
      bar.partial === false;

    return {
      name: "htf_aggregation_sanity",
      status: ok ? "PASS" : "FAIL",
      duration_ms: roundMs(start),
      message: ok
        ? "Deterministic 4x15min -> 1h OHLCV aggregation verified (open/high/low/close/volume/constituents)."
        : "HTF aggregation check produced unexpected OHLCV output.",
    };
  } catch (err) {
    return {
      name: "htf_aggregation_sanity",
      status: "FAIL",
      duration_ms: roundMs(start),
      message:
        err instanceof Error ? err.message : "HTF aggregation sanity failed",
    };
  }
}

async function runIngestIdempotencyCheck(
  client: PoolClient,
  redact: (s: string) => string
): Promise<SelfTestCheckResult> {
  const start = performance.now();
  await client.query("BEGIN");
  try {
    const first = await client.query<{ id: string }>(
      `INSERT INTO market_candles (
         symbol, timeframe, timestamp, open, high, low, close,
         spread_close, volume, volume_type, data_source
       ) VALUES ($1, '15min', '2025-01-07T09:00:00.000Z', 2650.00, 2653.00, 2649.00, 2652.00, 0.25, 420, 'tick', 'oanda')
       ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING
       RETURNING id`,
      [SYMBOL]
    );
    const second = await client.query<{ id: string }>(
      `INSERT INTO market_candles (
         symbol, timeframe, timestamp, open, high, low, close,
         spread_close, volume, volume_type, data_source
       ) VALUES ($1, '15min', '2025-01-07T09:00:00.000Z', 2650.00, 2653.00, 2649.00, 2652.00, 0.25, 420, 'tick', 'oanda')
       ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING
       RETURNING id`,
      [SYMBOL]
    );

    const ok = first.rows.length === 1 && second.rows.length === 0;
    return {
      name: "ingest_idempotency",
      status: ok ? "PASS" : "FAIL",
      duration_ms: roundMs(start),
      message: ok
        ? "ON CONFLICT DO NOTHING inserted once and ignored duplicate bar inside rolled-back tx."
        : "Idempotent candle insert check did not behave as expected.",
      details: {
        first_inserted: first.rows.length,
        second_inserted: second.rows.length,
        rolled_back: true,
      },
    };
  } catch (err) {
    return {
      name: "ingest_idempotency",
      status: "FAIL",
      duration_ms: roundMs(start),
      message:
        err instanceof Error ? redact(err.message) : "Idempotency check failed",
    };
  } finally {
    await client.query("ROLLBACK");
  }
}

async function runWsLoopbackHandshakeCheck(deps: {
  config: AppConfig;
  ingestionService: MarketIngestionService;
  logger: Logger;
}): Promise<SelfTestCheckResult> {
  const start = performance.now();
  const server = http.createServer();
  const wsServer = new GatewayWebSocketServer(
    deps.config,
    deps.ingestionService,
    deps.logger
  );
  wsServer.attach(server);

  try {
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => resolve());
    });

    const address = server.address() as AddressInfo | null;
    if (!address || typeof address.port !== "number") {
      throw new Error("Failed to bind ephemeral loopback port for WS self-test.");
    }

    const receivedTypes = await new Promise<string[]>((resolve, reject) => {
      const types: string[] = [];
      const ws = new WebSocket(`ws://127.0.0.1:${address.port}/ws`);
      const timer = setTimeout(() => {
        ws.terminate();
        reject(new Error("Timed out waiting for initial WS status/price handshake."));
      }, 3_000);

      ws.on("error", (err) => {
        clearTimeout(timer);
        reject(err);
      });

      ws.on("message", (raw) => {
        try {
          const parsed = JSON.parse(raw.toString("utf8")) as {
            type?: string;
            ts?: string;
          };
          if (typeof parsed.type === "string" && typeof parsed.ts === "string") {
            types.push(parsed.type);
          }
          if (types.includes("status") && types.includes("price")) {
            clearTimeout(timer);
            ws.close(1000, "selftest complete");
            resolve(types);
          }
        } catch {
          // ignore
        }
      });
    });

    return {
      name: "ws_loopback_handshake",
      status: "PASS",
      duration_ms: roundMs(start),
      message:
        "Loopback /ws upgrade handshake succeeded and delivered initial status + price frames.",
      details: {
        received_types: receivedTypes,
      },
    };
  } catch (err) {
    return {
      name: "ws_loopback_handshake",
      status: "FAIL",
      duration_ms: roundMs(start),
      message:
        err instanceof Error
          ? deps.logger.redact(err.message)
          : "WebSocket loopback handshake failed.",
    };
  } finally {
    await wsServer.close().catch(() => undefined);
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

export async function runDiagnosticsSelfTest(deps: {
  config: AppConfig;
  configStatus: ConfigStatus;
  pool: Pool | null;
  logger: Logger;
  marketManager?: MarketDataManager;
  ingestionService?: MarketIngestionService;
  mlClient?: MlServiceClient;
  contextService?: ContextService;
}): Promise<SelfTestPayload> {
  const {
    config,
    configStatus,
    pool,
    logger,
    marketManager,
    ingestionService,
    mlClient,
    contextService,
  } = deps;
  const checks: SelfTestCheckResult[] = [];

  // 1. config_loaded
  const configStart = performance.now();
  checks.push({
    name: "config_loaded",
    status: "PASS",
    duration_ms: roundMs(configStart),
    message: `Configuration validated (${config.NODE_ENV}, provider=${configStatus.activeProvider}).`,
    details: {
      active_provider: configStatus.activeProvider,
      oanda_configured: configStatus.oanda,
      twelvedata_configured: configStatus.twelveData,
      database_configured: configStatus.database,
      gemini_configured: configStatus.gemini,
      ml_service_configured: configStatus.mlService,
      finnhub_configured: configStatus.finnhub,
      fred_configured: configStatus.fred,
    },
  });

  let dbConnected = false;
  let coreMigrationPresent = false;

  // 2–5. Database & migration checks (Step 1)
  if (!pool) {
    const skipMsg =
      "Skipped because DATABASE_URL is not configured on the gateway.";
    checks.push(
      { name: "db_connect", status: "SKIPPED", duration_ms: 0, message: skipMsg },
      {
        name: "migrations_applied",
        status: "SKIPPED",
        duration_ms: 0,
        message: skipMsg,
      },
      {
        name: "candle_insert_roundtrip",
        status: "SKIPPED",
        duration_ms: 0,
        message: skipMsg,
      },
      {
        name: "candle_constraint_rejects_invalid",
        status: "SKIPPED",
        duration_ms: 0,
        message: skipMsg,
      }
    );
  } else {
    const dbStart = performance.now();
    try {
      await pool.query("SELECT 1");
      dbConnected = true;
      checks.push({
        name: "db_connect",
        status: "PASS",
        duration_ms: roundMs(dbStart),
        message: "PostgreSQL connection pool responded to SELECT 1.",
      });
    } catch (err) {
      checks.push({
        name: "db_connect",
        status: "FAIL",
        duration_ms: roundMs(dbStart),
        message:
          err instanceof Error
            ? logger.redact(err.message)
            : "Database connection failed.",
      });
    }

    if (!dbConnected) {
      const skipMsg = "Skipped because db_connect failed.";
      checks.push(
        {
          name: "migrations_applied",
          status: "SKIPPED",
          duration_ms: 0,
          message: skipMsg,
        },
        {
          name: "candle_insert_roundtrip",
          status: "SKIPPED",
          duration_ms: 0,
          message: skipMsg,
        },
        {
          name: "candle_constraint_rejects_invalid",
          status: "SKIPPED",
          duration_ms: 0,
          message: skipMsg,
        }
      );
    } else {
      const migStart = performance.now();
      try {
        const applied = await getAppliedMigrations(pool);
        coreMigrationPresent = applied.includes("001_market_core");
        checks.push({
          name: "migrations_applied",
          status: coreMigrationPresent ? "PASS" : "FAIL",
          duration_ms: roundMs(migStart),
          message: coreMigrationPresent
            ? `Gateway migrations verified (${applied.length} applied).`
            : "Required migration 001_market_core is not recorded in schema_migrations_gateway.",
          details: { applied },
        });
      } catch (err) {
        checks.push({
          name: "migrations_applied",
          status: "FAIL",
          duration_ms: roundMs(migStart),
          message:
            err instanceof Error
              ? logger.redact(err.message)
              : "Failed to inspect schema_migrations_gateway.",
        });
      }

      if (!coreMigrationPresent) {
        const skipMsg =
          "Skipped because migration 001_market_core is not applied yet.";
        checks.push(
          {
            name: "candle_insert_roundtrip",
            status: "SKIPPED",
            duration_ms: 0,
            message: skipMsg,
          },
          {
            name: "candle_constraint_rejects_invalid",
            status: "SKIPPED",
            duration_ms: 0,
            message: skipMsg,
          }
        );
      } else {
        const client = await pool.connect();
        try {
          checks.push(
            await runCandleInsertRoundtripCheck(client, logger.redact)
          );
          checks.push(
            await runCandleInvalidConstraintCheck(client, logger.redact)
          );
        } finally {
          client.release();
        }
      }
    }
  }

  // 6. Step 2: calendar_dst_sanity (pure, always runs)
  checks.push(runCalendarDstSanityCheck());

  // 7. Step 2: htf_aggregation_sanity (pure, always runs)
  checks.push(runHtfAggregationSanityCheck());

  // 8. Step 2: active_provider_connectivity (1 minimal live check when configured)
  const providerConfigured = Boolean(
    marketManager && marketManager.isAnyConfigured()
  );
  if (!providerConfigured || !marketManager) {
    checks.push({
      name: "active_provider_connectivity",
      status: "SKIPPED",
      duration_ms: 0,
      message:
        "Skipped because neither OANDA nor Twelve Data credentials are configured.",
    });
  } else {
    const provStart = performance.now();
    try {
      const quote = await marketManager.fetchLiveQuote("PRICE_POLL");
      checks.push({
        name: "active_provider_connectivity",
        status: "PASS",
        duration_ms: roundMs(provStart),
        message: `Live XAU/USD quote fetched from ${quote.provider} (${quote.price.toFixed(2)}, spread_is_assumed=${quote.spread_is_assumed}).`,
        details: {
          provider: quote.provider,
          spread_is_assumed: quote.spread_is_assumed,
          provider_timestamp: quote.provider_timestamp,
        },
      });
    } catch (err) {
      checks.push({
        name: "active_provider_connectivity",
        status: "FAIL",
        duration_ms: roundMs(provStart),
        message:
          err instanceof Error
            ? logger.redact(err.message)
            : "Active market provider connectivity check failed.",
      });
    }
  }

  // 9. Step 2: ingest_idempotency (SKIPPED if DB or provider unconfigured)
  if (!pool || !dbConnected || !coreMigrationPresent || !providerConfigured) {
    checks.push({
      name: "ingest_idempotency",
      status: "SKIPPED",
      duration_ms: 0,
      message:
        "Skipped because both a migrated PostgreSQL database and a market data provider must be configured.",
    });
  } else {
    const client = await pool.connect();
    try {
      checks.push(await runIngestIdempotencyCheck(client, logger.redact));
    } finally {
      client.release();
    }
  }

  // 10. Step 3-4: ws_loopback_handshake
  if (!ingestionService) {
    checks.push({
      name: "ws_loopback_handshake",
      status: "SKIPPED",
      duration_ms: 0,
      message: "Skipped because ingestion service was not supplied to diagnostics.",
    });
  } else {
    checks.push(
      await runWsLoopbackHandshakeCheck({ config, ingestionService, logger })
    );
  }

  // 11. Step 3-4: snapshot_freshness
  if (!ingestionService || !providerConfigured) {
    checks.push({
      name: "snapshot_freshness",
      status: "SKIPPED",
      duration_ms: 0,
      message:
        "Skipped because no market data provider is configured on the gateway.",
    });
  } else {
    const snapStart = performance.now();
    try {
      const freshness = await ingestionService.getSnapshotFreshness();
      if (!freshness.marketOpen) {
        checks.push({
          name: "snapshot_freshness",
          status: "SKIPPED",
          duration_ms: roundMs(snapStart),
          message:
            "Gold market is currently closed; snapshot freshness deferred until market open.",
          details: {
            data_status: freshness.dataStatus,
            age_seconds: freshness.ageSeconds,
          },
        });
      } else if (!freshness.hasSnapshot || freshness.ageSeconds === null) {
        checks.push({
          name: "snapshot_freshness",
          status: "SKIPPED",
          duration_ms: roundMs(snapStart),
          message:
            "No live snapshot polled yet; trigger Poll Now or wait for the next scheduler tick.",
          details: {
            data_status: freshness.dataStatus,
            stale_after_s: freshness.staleAfterSeconds,
          },
        });
      } else {
        const isFresh = freshness.ageSeconds <= freshness.staleAfterSeconds;
        checks.push({
          name: "snapshot_freshness",
          status: isFresh ? "PASS" : "FAIL",
          duration_ms: roundMs(snapStart),
          message: isFresh
            ? `Snapshot age ${freshness.ageSeconds}s is within threshold (${freshness.staleAfterSeconds}s).`
            : `Snapshot is stale (${freshness.ageSeconds}s > ${freshness.staleAfterSeconds}s threshold).`,
          details: {
            age_seconds: freshness.ageSeconds,
            stale_after_s: freshness.staleAfterSeconds,
            data_status: freshness.dataStatus,
          },
        });
      }
    } catch (err) {
      checks.push({
        name: "snapshot_freshness",
        status: "FAIL",
        duration_ms: roundMs(snapStart),
        message:
          err instanceof Error
            ? logger.redact(err.message)
            : "Snapshot freshness check failed.",
      });
    }
  }

  // 12. Step 6/8: ml_service_reachable
  if (!mlClient || !mlClient.isConfigured()) {
    checks.push({
      name: "ml_service_reachable",
      status: "SKIPPED",
      duration_ms: 0,
      message:
        "Skipped because ML_SERVICE_URL / ML_SERVICE_TOKEN is not configured on the gateway.",
    });
  } else {
    const mlStart = performance.now();
    try {
      const mlHealth = await mlClient.getHealth();
      checks.push({
        name: "ml_service_reachable",
        status: "PASS",
        duration_ms: roundMs(mlStart),
        message: `ml-service /v1/health responded (${mlHealth.status}, ${mlHealth.latency_ms}ms).`,
        details: {
          service: mlHealth.service,
          latency_ms: mlHealth.latency_ms,
        },
      });
    } catch (err) {
      checks.push({
        name: "ml_service_reachable",
        status: "FAIL",
        duration_ms: roundMs(mlStart),
        message:
          err instanceof Error
            ? logger.redact(err.message)
            : "ml-service health check failed.",
      });
    }
  }

  // 13. Step 9: finnhub_status
  if (!configStatus.finnhub || !contextService) {
    checks.push({
      name: "finnhub_status",
      status: "SKIPPED",
      duration_ms: 0,
      message: "Skipped because FINNHUB_API_KEY is not configured.",
    });
  } else {
    const fhStart = performance.now();
    const fhStatus = contextService.getStatus().finnhub;
    checks.push({
      name: "finnhub_status",
      status: fhStatus.status === "OK" ? "PASS" : "FAIL",
      duration_ms: roundMs(fhStart),
      message:
        fhStatus.status === "OK"
          ? `Finnhub economic calendar ready (last_fetch_at=${fhStatus.last_fetch_at ?? "pending"}).`
          : fhStatus.error ?? "Finnhub economic calendar unavailable.",
      details: {
        status: fhStatus.status,
        last_fetch_at: fhStatus.last_fetch_at,
      },
    });
  }

  // 14. Step 9: fred_status
  if (!configStatus.fred || !contextService) {
    checks.push({
      name: "fred_status",
      status: "SKIPPED",
      duration_ms: 0,
      message: "Skipped because FRED_API_KEY is not configured.",
    });
  } else {
    const frStart = performance.now();
    const frStatus = contextService.getStatus().fred;
    checks.push({
      name: "fred_status",
      status: frStatus.status === "OK" ? "PASS" : "FAIL",
      duration_ms: roundMs(frStart),
      message:
        frStatus.status === "OK"
          ? `FRED macro series ingestion ready (last_fetch_at=${frStatus.last_fetch_at ?? "pending"}).`
          : frStatus.error ?? "FRED macro series unavailable.",
      details: {
        status: frStatus.status,
        last_fetch_at: frStatus.last_fetch_at,
      },
    });
  }

  // 15. Step 9: event_risk_computes (pure deterministic boundary verification + service call)
  const riskStart = performance.now();
  try {
    const base = new Date("2025-05-07T18:00:00.000Z");
    const sampleEvent = {
      id: 1,
      provider: "finnhub",
      provider_event_id: null,
      country: "US",
      event: "FOMC Interest Rate Decision",
      category: "FOMC",
      impact: "high" as const,
      scheduled_at: base.toISOString(),
      actual: null,
      forecast: null,
      previous: null,
      unit: "%",
      fetched_at: base.toISOString(),
      updated_at: base.toISOString(),
    };
    const inWindow = computeEventRisk(
      [sampleEvent],
      new Date("2025-05-07T17:40:00.000Z"),
      config.EVENT_RISK_BEFORE_MIN,
      config.EVENT_RISK_AFTER_MIN
    );
    const outWindow = computeEventRisk(
      [sampleEvent],
      new Date("2025-05-07T17:00:00.000Z"),
      config.EVENT_RISK_BEFORE_MIN,
      config.EVENT_RISK_AFTER_MIN
    );
    const liveRisk = contextService ? await contextService.getEventRisk() : null;
    const passed =
      inWindow.in_risk_window === true &&
      inWindow.active_events.length === 1 &&
      outWindow.in_risk_window === false &&
      outWindow.next_high_impact?.minutes_until === 60;

    checks.push({
      name: "event_risk_computes",
      status: passed ? "PASS" : "FAIL",
      duration_ms: roundMs(riskStart),
      message: passed
        ? `Event-risk window (-${config.EVENT_RISK_BEFORE_MIN}m/+${config.EVENT_RISK_AFTER_MIN}m) boundary computation verified.`
        : "Event-risk boundary computation failed verification.",
      details: {
        window_before_min: config.EVENT_RISK_BEFORE_MIN,
        window_after_min: config.EVENT_RISK_AFTER_MIN,
        current_in_risk_window: liveRisk?.in_risk_window ?? false,
      },
    });
  } catch (err) {
    checks.push({
      name: "event_risk_computes",
      status: "FAIL",
      duration_ms: roundMs(riskStart),
      message:
        err instanceof Error
          ? logger.redact(err.message)
          : "Event-risk computation check failed.",
    });
  }

  const hasFail = checks.some((c) => c.status === "FAIL");
  const hasSkipped = checks.some((c) => c.status === "SKIPPED");
  const overall = hasFail ? "FAIL" : hasSkipped ? "PARTIAL" : "PASS";

  return {
    overall,
    executed_at: new Date().toISOString(),
    zero_rows_persisted: true,
    checks,
  };
}
