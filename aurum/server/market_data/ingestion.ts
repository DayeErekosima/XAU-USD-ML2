import type { Pool } from "pg";
import { SYMBOL } from "../../shared/constants.ts";
import type {
  AggregatedCandle,
  BackfillStatus,
  Candle,
  DataQualityEventType,
  DataQualityEventsPayload,
  DataStatus,
  FormingCandleSnapshot,
  MarketCandlesPayload,
  MarketHistoryPayload,
  MarketPricePayload,
  MarketProvider,
  MarketStatusPayload,
  StoredTimeframe,
  Timeframe,
} from "../../shared/contracts.ts";
import {
  getEffectivePollSeconds,
  getEffectiveStaleAfterSeconds,
  type AppConfig,
} from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import { validateCandle } from "../data_validation/index.ts";
import {
  DataQualityEventsRepository,
  IngestionRunsRepository,
  MarketCandlesRepository,
  MarketSnapshotRepository,
  type MarketSnapshotRow,
} from "../database/repositories.ts";
import {
  aggregate15mTo1dFallback,
  aggregate15mToHtf,
} from "./aggregation.ts";
import type { CreditBudgetManager } from "./budget.ts";
import {
  currentSessions,
  currentTradingDayOpen,
  expectedSlots15m,
  getNyParts,
  isMarketOpen,
  nextClose,
  nextOpen,
} from "./calendar.ts";
import type { MarketDataManager } from "./manager.ts";
import type { LiveQuote } from "./provider.ts";

/** Dedicated PostgreSQL advisory lock key for market tick execution. */
export const MARKET_TICK_LOCK_KEY = 710_420_002;
const FIFTEEN_MIN_MS = 15 * 60 * 1000;
const DAY_MS = 24 * 60 * 60 * 1000;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export interface TickResult {
  executed: boolean;
  skipped_reason?: string;
  data_status: DataStatus;
  candles_inserted: number;
  candles_rejected: number;
  quote_price: number | null;
}

export interface GapRepairResult {
  checked_slots: number;
  missing_found: number;
  gaps_attempted: number;
  candles_inserted: number;
  gaps_resolved: number;
  window_from: string;
  window_to: string;
}

export interface IngestionEventHook {
  onPriceUpdate?: (payload: MarketPricePayload) => void;
  onCandleClosed?: (timeframe: StoredTimeframe, candle: Candle) => void;
  onStatusChange?: (status: MarketStatusPayload) => void;
  onAnalysisUpdated?: (asOfCandle: string) => void;
}

export interface LowPriorityContextRunner {
  runBackgroundTick: (now?: Date) => Promise<void>;
}

export class MarketIngestionService {
  private tickInProgress = false;
  private lastPollAtMs = 0;
  private lastCandleCloseCheckSlotIso: string | null = null;
  private lastDailyCloseCheckIso: string | null = null;
  private schedulerTimer: ReturnType<typeof setInterval> | null = null;
  private eventHook: IngestionEventHook | null = null;
  private contextService: LowPriorityContextRunner | null = null;

  // Upstream OANDA pricing stream state (Steps 3-4)
  private streamLive = false;
  private lastStreamTickMs = 0;
  private lastStreamDbFlushMs = 0;

  // Ephemeral in-memory cache strictly from real provider fetches (used if DB is unconfigured)
  private memorySnapshot: MarketSnapshotRow | null = null;

  // Backfill state mirrored alongside ingestion_runs
  private backfillRunning = false;
  private backfillState: BackfillStatus = {
    state: "IDLE",
    progress_pct: 0,
    candles_inserted: 0,
    earliest_reached: null,
    error: null,
  };

  constructor(
    private readonly config: AppConfig,
    private readonly pool: Pool | null,
    private readonly manager: MarketDataManager,
    private readonly budget: CreditBudgetManager,
    private readonly logger: Logger
  ) {}

  setEventHook(hook: IngestionEventHook | null): void {
    this.eventHook = hook;
  }

  setContextService(ctx: LowPriorityContextRunner | null): void {
    this.contextService = ctx;
  }

  async getLatestCandleTimestamp(
    timeframe: StoredTimeframe = "15min"
  ): Promise<string | null> {
    if (this.pool) {
      try {
        const latest = await new MarketCandlesRepository(
          this.pool
        ).getLatestCandle(timeframe);
        if (latest?.timestamp) return latest.timestamp;
      } catch {
        // Non-fatal; fall back to snapshot forming timestamp
      }
    }
    return this.memorySnapshot?.forming_timestamp
      ? new Date(this.memorySnapshot.forming_timestamp).toISOString()
      : null;
  }

  setStreamLive(active: boolean): void {
    const changed = this.streamLive !== active;
    this.streamLive = active;
    if (!active) {
      this.lastStreamTickMs = 0;
    }
    if (changed && this.eventHook?.onStatusChange) {
      void this.getMarketStatus()
        .then((status) => this.eventHook?.onStatusChange?.(status))
        .catch(() => undefined);
    }
  }

  isStreamLive(now: Date = new Date()): boolean {
    if (!this.streamLive || !isMarketOpen(now)) return false;
    if (this.lastStreamTickMs <= 0) return false;
    return now.getTime() - this.lastStreamTickMs <= 30_000;
  }

  /**
   * Applies a live OANDA stream pricing tick to the in-memory snapshot and forming 15m candle,
   * flushes market_snapshot to PostgreSQL at most every 2s, and returns the live MarketPricePayload.
   */
  applyLiveStreamPrice(input: {
    bid: number;
    ask: number;
    mid: number;
    spread: number;
    providerTimestamp: string;
  }): MarketPricePayload {
    const now = new Date();
    const nowMs = now.getTime();
    const nowIso = now.toISOString();
    const tickMs = new Date(input.providerTimestamp).getTime();
    const effectiveTickMs = Number.isNaN(tickMs) ? nowMs : tickMs;
    const slotIso = new Date(
      Math.floor(effectiveTickMs / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS
    ).toISOString();

    this.streamLive = true;
    this.lastStreamTickMs = nowMs;

    const prev = this.memorySnapshot;
    const sameFormingSlot =
      prev !== null &&
      prev.forming_timestamp !== null &&
      new Date(prev.forming_timestamp).toISOString() === slotIso;

    const formingOpen =
      sameFormingSlot && prev?.forming_open !== null
        ? Number(prev.forming_open)
        : input.mid;
    const formingHigh =
      sameFormingSlot && prev?.forming_high !== null
        ? Math.max(Number(prev.forming_high), input.mid)
        : input.mid;
    const formingLow =
      sameFormingSlot && prev?.forming_low !== null
        ? Math.min(Number(prev.forming_low), input.mid)
        : input.mid;
    const formingClose = input.mid;
    const formingVolume =
      sameFormingSlot && prev?.forming_volume !== null
        ? Number(prev.forming_volume)
        : null;

    const previousClose =
      prev?.previous_close !== null && prev?.previous_close !== undefined
        ? Number(prev.previous_close)
        : null;

    const dataStatus: DataStatus = isMarketOpen(now) ? "LIVE" : "MARKET_CLOSED";

    this.memorySnapshot = {
      symbol: SYMBOL,
      last_price: String(input.mid),
      bid: String(input.bid),
      ask: String(input.ask),
      spread: String(input.spread),
      spread_is_assumed: false,
      forming_open: String(formingOpen),
      forming_high: String(formingHigh),
      forming_low: String(formingLow),
      forming_close: String(formingClose),
      forming_volume: formingVolume !== null ? String(formingVolume) : null,
      forming_timestamp: slotIso,
      previous_close: previousClose !== null ? String(previousClose) : null,
      provider_timestamp: input.providerTimestamp,
      fetched_at: nowIso,
      source: "oanda",
      data_status: dataStatus,
      updated_at: nowIso,
    };

    // Persist market_snapshot to Postgres at most once every 2 seconds
    if (this.pool && nowMs - this.lastStreamDbFlushMs >= 2_000) {
      this.lastStreamDbFlushMs = nowMs;
      const snapRepo = new MarketSnapshotRepository(this.pool);
      void snapRepo
        .upsertSnapshot({
          last_price: input.mid,
          bid: input.bid,
          ask: input.ask,
          spread: input.spread,
          spread_is_assumed: false,
          forming_open: formingOpen,
          forming_high: formingHigh,
          forming_low: formingLow,
          forming_close: formingClose,
          forming_volume: formingVolume,
          forming_timestamp: slotIso,
          previous_close: previousClose,
          provider_timestamp: input.providerTimestamp,
          fetched_at: nowIso,
          source: "oanda",
          data_status: dataStatus,
        })
        .catch((err) => {
          this.logger.warn("Failed to flush live stream snapshot to DB", {
            error: err instanceof Error ? err.message : String(err),
          });
        });
    }

    const dailyChangeAbs =
      previousClose !== null
        ? Math.round((input.mid - previousClose) * 100_000) / 100_000
        : null;
    const dailyChangePct =
      previousClose !== null && previousClose > 0
        ? Math.round(((input.mid - previousClose) / previousClose) * 10_000) / 100
        : null;

    const payload: MarketPricePayload = {
      price: input.mid,
      bid: input.bid,
      ask: input.ask,
      spread: input.spread,
      bid_ask_available: true,
      spread_is_assumed: false,
      forming_candle: {
        timestamp: slotIso,
        open: formingOpen,
        high: formingHigh,
        low: formingLow,
        close: formingClose,
        volume: formingVolume,
        is_complete: false,
      },
      previous_close: previousClose,
      daily_change_abs: dailyChangeAbs,
      daily_change_pct: dailyChangePct,
      sessions: currentSessions(now),
      provider: "oanda",
      provider_timestamp: input.providerTimestamp,
      fetched_at: nowIso,
      age_seconds: 0,
      volume: formingVolume,
      volume_type: formingVolume !== null ? "tick" : "none",
    };

    return payload;
  }

  private async logQualityEvent(input: {
    timeframe?: string | null;
    event_type: DataQualityEventType;
    candle_timestamp?: string | null;
    details?: Record<string, unknown> | null;
  }): Promise<void> {
    if (!this.pool) return;
    try {
      const repo = new DataQualityEventsRepository(this.pool);
      await repo.logEvent(input);
    } catch (err) {
      this.logger.warn("Failed to persist data quality event", {
        event_type: input.event_type,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  /**
   * Validates and persists completed candles using ON CONFLICT DO NOTHING.
   * Logs REJECTED_CANDLE, SUSPECT_MOVE, and REVISION events into data_quality_events.
   */
  async persistValidatedCandles(
    candles: readonly Candle[],
    now: Date = new Date()
  ): Promise<{
    received: number;
    inserted: number;
    duplicates: number;
    rejected: number;
  }> {
    if (candles.length === 0) {
      return { received: 0, inserted: 0, duplicates: 0, rejected: 0 };
    }

    const validRows: Array<Candle & { timeframe: StoredTimeframe }> = [];
    let rejected = 0;
    let prevClose: number | null = null;

    for (const c of candles) {
      const check = validateCandle(c, now, prevClose);
      if (!check.valid || !check.normalized) {
        rejected += 1;
        await this.logQualityEvent({
          timeframe: c.timeframe,
          event_type: "REJECTED_CANDLE",
          candle_timestamp:
            typeof c.timestamp === "string" && !Number.isNaN(new Date(c.timestamp).getTime())
              ? new Date(c.timestamp).toISOString()
              : null,
          details: {
            reasons: check.reasons,
            provider: c.data_source,
          },
        });
        continue;
      }

      if (check.suspectMove) {
        await this.logQualityEvent({
          timeframe: check.normalized.timeframe,
          event_type: "SUSPECT_MOVE",
          candle_timestamp: check.normalized.timestamp,
          details: {
            move_pct: check.movePct,
            open: check.normalized.open,
            high: check.normalized.high,
            low: check.normalized.low,
            close: check.normalized.close,
            provider: check.normalized.data_source,
          },
        });
      }

      prevClose = check.normalized.close;
      validRows.push(check.normalized);
    }

    if (!this.pool || validRows.length === 0) {
      return {
        received: candles.length,
        inserted: 0,
        duplicates: 0,
        rejected,
      };
    }

    const candlesRepo = new MarketCandlesRepository(this.pool);
    const batchResult = await candlesRepo.insertCandlesIdempotent(validRows);

    for (const rev of batchResult.revisions) {
      await this.logQualityEvent({
        timeframe: rev.timeframe,
        event_type: "REVISION",
        candle_timestamp: rev.timestamp,
        details: {
          provider: rev.provider,
          stored: rev.stored,
          incoming: rev.incoming,
        },
      });
    }

    // Resolve any open MISSING_CANDLE events matching newly inserted candles
    const groupedByTf = new Map<StoredTimeframe, string[]>();
    for (const row of validRows) {
      const list = groupedByTf.get(row.timeframe);
      if (list) list.push(row.timestamp);
      else groupedByTf.set(row.timeframe, [row.timestamp]);
    }

    const dqRepo = new DataQualityEventsRepository(this.pool);
    for (const [tf, timestamps] of groupedByTf.entries()) {
      await dqRepo.resolveMissingCandles(tf, timestamps);
    }

    return {
      received: candles.length,
      inserted: batchResult.inserted,
      duplicates: batchResult.duplicates,
      rejected,
    };
  }

  private async upsertSnapshot(
    quote: LiveQuote | null,
    forming: Candle | null,
    previousClose: number | null,
    dataStatus: DataStatus
  ): Promise<void> {
    const nowIso = new Date().toISOString();
    const row: MarketSnapshotRow = {
      symbol: SYMBOL,
      last_price: quote ? String(quote.price) : this.memorySnapshot?.last_price ?? null,
      bid: quote && quote.bid !== null ? String(quote.bid) : null,
      ask: quote && quote.ask !== null ? String(quote.ask) : null,
      spread: quote ? String(quote.spread) : null,
      spread_is_assumed: quote ? quote.spread_is_assumed : true,
      forming_open: forming ? String(forming.open) : this.memorySnapshot?.forming_open ?? null,
      forming_high: forming ? String(forming.high) : this.memorySnapshot?.forming_high ?? null,
      forming_low: forming ? String(forming.low) : this.memorySnapshot?.forming_low ?? null,
      forming_close: forming ? String(forming.close) : this.memorySnapshot?.forming_close ?? null,
      forming_volume:
        forming && forming.volume !== null
          ? String(forming.volume)
          : this.memorySnapshot?.forming_volume ?? null,
      forming_timestamp: forming ? forming.timestamp : this.memorySnapshot?.forming_timestamp ?? null,
      previous_close:
        previousClose !== null
          ? String(previousClose)
          : this.memorySnapshot?.previous_close ?? null,
      provider_timestamp: quote
        ? quote.provider_timestamp
        : this.memorySnapshot?.provider_timestamp ?? null,
      fetched_at: quote ? quote.fetched_at : this.memorySnapshot?.fetched_at ?? null,
      source: quote ? quote.provider : this.memorySnapshot?.source ?? null,
      data_status: dataStatus,
      updated_at: nowIso,
    };
    this.memorySnapshot = row;

    if (!this.pool) return;
    const snapRepo = new MarketSnapshotRepository(this.pool);
    await snapRepo.upsertSnapshot({
      last_price: quote ? quote.price : null,
      bid: quote ? quote.bid : null,
      ask: quote ? quote.ask : null,
      spread: quote ? quote.spread : null,
      spread_is_assumed: quote ? quote.spread_is_assumed : true,
      forming_open: forming ? forming.open : null,
      forming_high: forming ? forming.high : null,
      forming_low: forming ? forming.low : null,
      forming_close: forming ? forming.close : null,
      forming_volume: forming ? forming.volume : null,
      forming_timestamp: forming ? forming.timestamp : null,
      previous_close: previousClose,
      provider_timestamp: quote ? quote.provider_timestamp : null,
      fetched_at: quote ? quote.fetched_at : null,
      source: quote ? quote.provider : null,
      data_status: dataStatus,
    });
  }

  /**
   * Executes one scheduled or manual ingestion tick under a PostgreSQL session advisory lock
   * (`pg_try_advisory_lock`) so overlapping cron/internal ticks never duplicate work.
   */
  async runTick(
    options: { force?: boolean; kind?: "poll" | "candle_close" } = {}
  ): Promise<TickResult> {
    const now = new Date();

    if (!this.manager.isAnyConfigured()) {
      return {
        executed: false,
        skipped_reason: "NOT_CONFIGURED",
        data_status: "NOT_CONFIGURED",
        candles_inserted: 0,
        candles_rejected: 0,
        quote_price: null,
      };
    }

    if (this.tickInProgress) {
      return {
        executed: false,
        skipped_reason: "TICK_IN_PROGRESS",
        data_status: await this.computeCurrentDataStatus(now),
        candles_inserted: 0,
        candles_rejected: 0,
        quote_price: null,
      };
    }

    this.tickInProgress = true;
    let lockClient = null;
    try {
      if (this.pool) {
        lockClient = await this.pool.connect();
        const lockRes = await lockClient.query<{ locked: boolean }>(
          "SELECT pg_try_advisory_lock($1) AS locked",
          [MARKET_TICK_LOCK_KEY]
        );
        if (!lockRes.rows[0]?.locked) {
          return {
            executed: false,
            skipped_reason: "ADVISORY_LOCK_HELD",
            data_status: await this.computeCurrentDataStatus(now),
            candles_inserted: 0,
            candles_rejected: 0,
            quote_price: null,
          };
        }
      }

      if (!isMarketOpen(now) && !options.force) {
        if (this.pool) {
          await new MarketSnapshotRepository(this.pool).markStatus(
            "MARKET_CLOSED"
          );
        }
        if (this.memorySnapshot) {
          this.memorySnapshot.data_status = "MARKET_CLOSED";
        }
        return {
          executed: true,
          skipped_reason: "MARKET_CLOSED",
          data_status: "MARKET_CLOSED",
          candles_inserted: 0,
          candles_rejected: 0,
          quote_price: null,
        };
      }

      const activeProvider = this.manager.getActiveProviderName();
      const effectivePollMs =
        getEffectivePollSeconds(this.config, activeProvider) * 1000;

      // Determine whether we are within 90s of a 15min close or 17:00 NY daily close
      const msInto15m = now.getTime() % FIFTEEN_MIN_MS;
      const in15mCloseWindow = msInto15m <= 90_000;
      const justClosed15mSlotIso = new Date(
        Math.floor(now.getTime() / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS -
          FIFTEEN_MIN_MS
      ).toISOString();

      const nyNow = getNyParts(now);
      const inDailyCloseWindow =
        nyNow.hour === 17 &&
        nyNow.minute <= 1 &&
        nyNow.weekday >= 1 &&
        nyNow.weekday <= 5;

      const dueForPoll =
        Boolean(options.force) ||
        now.getTime() - this.lastPollAtMs >= effectivePollMs;
      const dueFor15mClose =
        in15mCloseWindow &&
        this.lastCandleCloseCheckSlotIso !== justClosed15mSlotIso;
      const dueForDailyClose =
        inDailyCloseWindow &&
        this.lastDailyCloseCheckIso !== nyNow.dateKey;

      if (!dueForPoll && !dueFor15mClose && !dueForDailyClose) {
        return {
          executed: false,
          skipped_reason: "POLL_INTERVAL_NOT_ELAPSED",
          data_status: await this.computeCurrentDataStatus(now),
          candles_inserted: 0,
          candles_rejected: 0,
          quote_price: null,
        };
      }

      const runKind =
        options.kind ??
        (dueFor15mClose || dueForDailyClose ? "candle_close" : "poll");
      const runsRepo = this.pool ? new IngestionRunsRepository(this.pool) : null;
      const runId = runsRepo
        ? await runsRepo.createRun({
            provider: activeProvider,
            timeframe: "15min",
            kind: runKind,
          })
        : null;

      try {
        const priority =
          runKind === "candle_close" ? "CANDLE_CLOSE" : "PRICE_POLL";

        const [quote, candleResult] = await Promise.all([
          this.manager.fetchLiveQuote(priority),
          this.manager.fetchCandles({
            timeframe: "15min",
            count: 3,
            priority,
          }),
        ]);

        const persistStats = await this.persistValidatedCandles(
          candleResult.completed,
          now
        );

        let totalInserted = persistStats.inserted;
        let totalRejected = persistStats.rejected;
        let totalCredits = quote.creditsUsed + candleResult.creditsUsed;

        // If in 15min close window, confirm just-closed bar was captured; otherwise log STALE_DATA
        if (dueFor15mClose && isMarketOpen(new Date(justClosed15mSlotIso))) {
          this.lastCandleCloseCheckSlotIso = justClosed15mSlotIso;
          const gotClosedSlot = candleResult.completed.some(
            (c) => c.timestamp === justClosed15mSlotIso
          );
          if (!gotClosedSlot && this.pool) {
            const existing = await new MarketCandlesRepository(
              this.pool
            ).getTimestampsInRange(
              "15min",
              new Date(justClosed15mSlotIso),
              new Date(new Date(justClosed15mSlotIso).getTime() + FIFTEEN_MIN_MS)
            );
            if (!existing.has(justClosed15mSlotIso)) {
              await this.logQualityEvent({
                timeframe: "15min",
                event_type: "STALE_DATA",
                candle_timestamp: justClosed15mSlotIso,
                details: {
                  reason:
                    "Expected newly closed 15min candle was not returned within 90s close window.",
                  provider: candleResult.provider,
                },
              });
            }
          }
        }

        // Daily close check at 17:00 NY
        if (dueForDailyClose) {
          this.lastDailyCloseCheckIso = nyNow.dateKey;
          try {
            const dailyRes = await this.manager.fetchCandles({
              timeframe: "1d",
              count: 3,
              priority: "CANDLE_CLOSE",
            });
            const dailyStats = await this.persistValidatedCandles(
              dailyRes.completed,
              now
            );
            totalInserted += dailyStats.inserted;
            totalRejected += dailyStats.rejected;
            totalCredits += dailyRes.creditsUsed;
          } catch (dailyErr) {
            this.logger.warn("Daily candle close fetch failed", {
              error:
                dailyErr instanceof Error ? dailyErr.message : String(dailyErr),
            });
          }
        }

        // Look up previous daily close for daily change calculation
        let previousClose: number | null = null;
        if (this.pool) {
          const latestDaily = await new MarketCandlesRepository(
            this.pool
          ).getLatestCandle("1d");
          previousClose = latestDaily?.close ?? null;
        }

        const effectiveStatus: DataStatus = !isMarketOpen(now)
          ? "MARKET_CLOSED"
          : this.isStreamLive(now)
            ? "LIVE"
            : "DELAYED";
        await this.upsertSnapshot(
          quote,
          candleResult.forming,
          previousClose,
          effectiveStatus
        );

        this.lastPollAtMs = now.getTime();

        if (runsRepo && runId) {
          await runsRepo.updateRun(runId, {
            status: "SUCCESS",
            finished: true,
            candles_received: persistStats.received,
            candles_inserted: totalInserted,
            candles_duplicate: persistStats.duplicates,
            candles_rejected: totalRejected,
            credits_used: totalCredits,
          });
        }

        // Broadcast newly closed candles, analysis_updated, live price, and status to WS subscribers
        if (this.eventHook) {
          if (persistStats.inserted > 0 && candleResult.completed.length > 0) {
            const newlyClosed = candleResult.completed.slice(
              -persistStats.inserted
            );
            let latestClosedTs: string | null = null;
            for (const c of newlyClosed) {
              if (c.timeframe === "15min" || c.timeframe === "1d") {
                this.eventHook.onCandleClosed?.(c.timeframe, c);
                latestClosedTs = c.timestamp;
              }
            }
            if (latestClosedTs) {
              this.eventHook.onAnalysisUpdated?.(latestClosedTs);
            }
          }
          if (this.eventHook.onPriceUpdate) {
            void this.getMarketPrice()
              .then((res) => this.eventHook?.onPriceUpdate?.(res.data))
              .catch(() => undefined);
          }
          if (this.eventHook.onStatusChange) {
            void this.getMarketStatus()
              .then((st) => this.eventHook?.onStatusChange?.(st))
              .catch(() => undefined);
          }
        }

        // Low-priority Finnhub/FRED background refresh (never awaits or delays OANDA data)
        if (this.contextService) {
          void this.contextService.runBackgroundTick(now);
        }

        return {
          executed: true,
          data_status: effectiveStatus,
          candles_inserted: totalInserted,
          candles_rejected: totalRejected,
          quote_price: quote.price,
        };
      } catch (err) {
        const safeErr = this.logger.redact(
          err instanceof Error ? err.message : String(err)
        );
        if (runsRepo && runId) {
          await runsRepo.updateRun(runId, {
            status: "FAILED",
            finished: true,
            error: safeErr,
          });
        }
        throw err;
      }
    } finally {
      if (lockClient) {
        await lockClient
          .query("SELECT pg_advisory_unlock($1)", [MARKET_TICK_LOCK_KEY])
          .catch(() => undefined);
        lockClient.release();
      }
      this.tickInProgress = false;
    }
  }

  /**
   * Starts historical backfill in the background (up to BACKFILL_YEARS for 15min and 10y for 1d).
   * Walks backward in chunks of up to 5000 bars, throttling OANDA politely and obeying Twelve Data budgets.
   */
  async startBackfill(
    options: {
      timeframes?: StoredTimeframe[];
      years15m?: number;
      years1d?: number;
    } = {}
  ): Promise<{ started: boolean; status: BackfillStatus }> {
    if (!this.manager.isAnyConfigured()) {
      return {
        started: false,
        status: {
          ...this.backfillState,
          state: "FAILED",
          error: "No market data provider is configured.",
        },
      };
    }

    if (!this.pool) {
      return {
        started: false,
        status: {
          ...this.backfillState,
          state: "FAILED",
          error: "DATABASE_URL must be configured to persist historical backfill.",
        },
      };
    }

    if (this.backfillRunning) {
      return { started: false, status: { ...this.backfillState } };
    }

    const timeframes: StoredTimeframe[] = options.timeframes ?? ["15min", "1d"];
    const years15m = options.years15m ?? this.config.BACKFILL_YEARS;
    const years1d = options.years1d ?? 10;

    this.backfillRunning = true;
    this.backfillState = {
      state: "RUNNING",
      progress_pct: 0,
      candles_inserted: 0,
      earliest_reached: null,
      error: null,
    };

    void this.executeBackfillLoop(timeframes, years15m, years1d);
    return { started: true, status: { ...this.backfillState } };
  }

  private async executeBackfillLoop(
    timeframes: StoredTimeframe[],
    years15m: number,
    years1d: number
  ): Promise<void> {
    if (!this.pool) {
      this.backfillRunning = false;
      return;
    }

    const runsRepo = new IngestionRunsRepository(this.pool);
    const providerName = this.manager.getActiveProviderName();
    const now = new Date();
    const runId = await runsRepo.createRun({
      provider: providerName,
      timeframe: timeframes.join(","),
      kind: "backfill",
      requested_to: now,
    });

    let totalReceived = 0;
    let totalInserted = 0;
    let totalDuplicates = 0;
    let totalRejected = 0;
    let totalCredits = 0;

    try {
      const totalSpanMs = timeframes.reduce((sum, tf) => {
        const yrs = tf === "15min" ? years15m : years1d;
        return sum + yrs * 365 * DAY_MS;
      }, 0);
      let coveredMs = 0;

      for (const tf of timeframes) {
        const yrs = tf === "15min" ? years15m : years1d;
        const targetStartMs = now.getTime() - yrs * 365 * DAY_MS;
        let cursorToMs = now.getTime();
        const chunkCount = providerName === "oanda" ? 5000 : 1000;
        const maxChunks = tf === "15min" ? 60 : 15;

        for (let chunk = 0; chunk < maxChunks; chunk++) {
          if (cursorToMs <= targetStartMs) break;

          const res = await this.manager.fetchCandles({
            timeframe: tf,
            to: new Date(cursorToMs),
            count: chunkCount,
            priority: "BACKFILL",
          });

          totalCredits += res.creditsUsed;
          if (res.completed.length === 0) {
            break;
          }

          const stats = await this.persistValidatedCandles(res.completed, now);
          totalReceived += stats.received;
          totalInserted += stats.inserted;
          totalDuplicates += stats.duplicates;
          totalRejected += stats.rejected;

          const earliestBar = res.completed[0];
          if (!earliestBar) break;

          const earliestMs = new Date(earliestBar.timestamp).getTime();
          if (earliestMs >= cursorToMs) {
            break; // No further backward progress from provider
          }

          const stepMs = Math.min(
            cursorToMs - earliestMs,
            cursorToMs - targetStartMs
          );
          coveredMs += Math.max(0, stepMs);
          cursorToMs = earliestMs - 1000;

          const pct = Math.min(
            99,
            Math.round((coveredMs / Math.max(1, totalSpanMs)) * 1000) / 10
          );

          this.backfillState = {
            state: "RUNNING",
            progress_pct: pct,
            candles_inserted: totalInserted,
            earliest_reached: earliestBar.timestamp,
            error: null,
          };

          await runsRepo.updateRun(runId, {
            candles_received: totalReceived,
            candles_inserted: totalInserted,
            candles_duplicate: totalDuplicates,
            candles_rejected: totalRejected,
            credits_used: totalCredits,
            cursor: {
              timeframe: tf,
              earliest_reached: earliestBar.timestamp,
              progress_pct: pct,
            },
          });

          // Polite throttle (~3-4 req/s on OANDA; slower for Twelve Data)
          await sleep(providerName === "oanda" ? 300 : 1200);
        }
      }

      this.backfillState = {
        ...this.backfillState,
        state: "COMPLETED",
        progress_pct: 100,
        candles_inserted: totalInserted,
        error: null,
      };

      await runsRepo.updateRun(runId, {
        status: "COMPLETED",
        finished: true,
        candles_received: totalReceived,
        candles_inserted: totalInserted,
        candles_duplicate: totalDuplicates,
        candles_rejected: totalRejected,
        credits_used: totalCredits,
        cursor: {
          earliest_reached: this.backfillState.earliest_reached,
          progress_pct: 100,
        },
      });
    } catch (err) {
      const safeErr = this.logger.redact(
        err instanceof Error ? err.message : String(err)
      );
      this.backfillState = {
        ...this.backfillState,
        state: "FAILED",
        candles_inserted: totalInserted,
        error: safeErr,
      };
      await runsRepo.updateRun(runId, {
        status: "FAILED",
        finished: true,
        candles_received: totalReceived,
        candles_inserted: totalInserted,
        candles_duplicate: totalDuplicates,
        candles_rejected: totalRejected,
        credits_used: totalCredits,
        error: safeErr,
        cursor: {
          earliest_reached: this.backfillState.earliest_reached,
          progress_pct: this.backfillState.progress_pct,
        },
      });
    } finally {
      this.backfillRunning = false;
    }
  }

  /**
   * Compares expected 15min gold-calendar slots against stored candles over a range,
   * logs deduplicated MISSING_CANDLE events, attempts one targeted fetch per contiguous
   * gap window, and resolves filled gaps.
   */
  async repairGaps(
    options: { from?: Date; to?: Date; maxWindows?: number } = {}
  ): Promise<GapRepairResult> {
    const now = new Date();
    const to = options.to ?? new Date(Math.floor(now.getTime() / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS);
    const from = options.from ?? new Date(to.getTime() - 7 * DAY_MS);
    const maxWindows = options.maxWindows ?? 20;

    const expected = expectedSlots15m(from, to);
    if (!this.pool) {
      return {
        checked_slots: expected.length,
        missing_found: 0,
        gaps_attempted: 0,
        candles_inserted: 0,
        gaps_resolved: 0,
        window_from: from.toISOString(),
        window_to: to.toISOString(),
      };
    }

    const candlesRepo = new MarketCandlesRepository(this.pool);
    const dqRepo = new DataQualityEventsRepository(this.pool);
    const stored = await candlesRepo.getTimestampsInRange("15min", from, to);

    const missingSlots: Date[] = [];
    for (const slot of expected) {
      if (!stored.has(slot.toISOString())) {
        missingSlots.push(slot);
        await dqRepo.logMissingCandleDedup("15min", slot.toISOString(), {
          detected_by: "gap_repair",
        });
      }
    }

    if (missingSlots.length === 0 || !this.manager.isAnyConfigured()) {
      return {
        checked_slots: expected.length,
        missing_found: missingSlots.length,
        gaps_attempted: 0,
        candles_inserted: 0,
        gaps_resolved: 0,
        window_from: from.toISOString(),
        window_to: to.toISOString(),
      };
    }

    // Group contiguous missing slots into minimal provider fetch windows
    const windows: Array<{ start: Date; end: Date; slots: string[] }> = [];
    for (const slot of missingSlots) {
      const current = windows[windows.length - 1];
      if (
        current &&
        slot.getTime() - current.end.getTime() <= 4 * FIFTEEN_MIN_MS &&
        current.slots.length < 400
      ) {
        current.end = slot;
        current.slots.push(slot.toISOString());
      } else {
        windows.push({
          start: slot,
          end: slot,
          slots: [slot.toISOString()],
        });
      }
    }

    const runsRepo = new IngestionRunsRepository(this.pool);
    const runId = await runsRepo.createRun({
      provider: this.manager.getActiveProviderName(),
      timeframe: "15min",
      kind: "gap_repair",
      requested_from: from,
      requested_to: to,
    });

    let gapsAttempted = 0;
    let totalInserted = 0;
    let totalResolved = 0;
    let totalCredits = 0;

    try {
      for (const win of windows.slice(0, maxWindows)) {
        gapsAttempted += 1;
        const fetchFrom = new Date(win.start.getTime() - FIFTEEN_MIN_MS);
        const fetchTo = new Date(win.end.getTime() + 2 * FIFTEEN_MIN_MS);

        const res = await this.manager.fetchCandles({
          timeframe: "15min",
          from: fetchFrom,
          to: fetchTo,
          priority: "BACKFILL",
        });
        totalCredits += res.creditsUsed;

        const stats = await this.persistValidatedCandles(res.completed, now);
        totalInserted += stats.inserted;

        const filledSet = new Set(res.completed.map((c) => c.timestamp));
        const resolvedTimestamps = win.slots.filter((ts) => filledSet.has(ts));
        totalResolved += await dqRepo.resolveMissingCandles(
          "15min",
          resolvedTimestamps
        );
      }

      await runsRepo.updateRun(runId, {
        status: "COMPLETED",
        finished: true,
        candles_inserted: totalInserted,
        credits_used: totalCredits,
      });
    } catch (err) {
      await runsRepo.updateRun(runId, {
        status: "FAILED",
        finished: true,
        candles_inserted: totalInserted,
        credits_used: totalCredits,
        error: this.logger.redact(
          err instanceof Error ? err.message : String(err)
        ),
      });
    }

    return {
      checked_slots: expected.length,
      missing_found: missingSlots.length,
      gaps_attempted: gapsAttempted,
      candles_inserted: totalInserted,
      gaps_resolved: totalResolved,
      window_from: from.toISOString(),
      window_to: to.toISOString(),
    };
  }

  async computeCurrentDataStatus(now: Date = new Date()): Promise<DataStatus> {
    if (!this.manager.isAnyConfigured()) {
      return "NOT_CONFIGURED";
    }
    if (!isMarketOpen(now)) {
      return "MARKET_CLOSED";
    }
    if (this.isStreamLive(now)) {
      return "LIVE";
    }

    const snapshot = await this.loadSnapshot();
    const state = this.manager.getState();

    if (!snapshot || !snapshot.fetched_at) {
      return state.circuit_state === "OPEN" ? "UNAVAILABLE" : "UNAVAILABLE";
    }

    const ageSec = Math.max(
      0,
      Math.floor((now.getTime() - new Date(snapshot.fetched_at).getTime()) / 1000)
    );
    const staleAfter = getEffectiveStaleAfterSeconds(
      this.config,
      state.active_provider
    );

    if (ageSec > staleAfter) {
      return "STALE";
    }
    return "DELAYED";
  }

  /**
   * Returns up to `limit` (capped at 20) completed 15min candles strictly after `since`
   * for WebSocket reconnect resync.
   */
  async getCompletedCandlesSince(
    since: Date,
    limit = 20
  ): Promise<Candle[]> {
    if (!this.pool) return [];
    const safeLimit = Math.min(Math.max(1, limit), 20);
    const repo = new MarketCandlesRepository(this.pool);
    return repo.queryCandles({
      timeframe: "15min",
      after: since,
      limit: safeLimit,
    });
  }

  async getSnapshotFreshness(now: Date = new Date()): Promise<{
    hasSnapshot: boolean;
    ageSeconds: number | null;
    staleAfterSeconds: number;
    dataStatus: DataStatus;
    marketOpen: boolean;
  }> {
    const state = this.manager.getState();
    const staleAfterSeconds = getEffectiveStaleAfterSeconds(
      this.config,
      state.active_provider
    );
    const dataStatus = await this.computeCurrentDataStatus(now);
    const snapshot = await this.loadSnapshot();
    const ageSeconds =
      snapshot?.fetched_at !== null && snapshot?.fetched_at !== undefined
        ? Math.max(
            0,
            Math.floor(
              (now.getTime() - new Date(snapshot.fetched_at).getTime()) / 1000
            )
          )
        : null;

    return {
      hasSnapshot: Boolean(snapshot && snapshot.last_price !== null),
      ageSeconds,
      staleAfterSeconds,
      dataStatus,
      marketOpen: isMarketOpen(now),
    };
  }

  private async loadSnapshot(): Promise<MarketSnapshotRow | null> {
    if (this.pool) {
      try {
        const snap = await new MarketSnapshotRepository(this.pool).getSnapshot();
        if (snap) return snap;
      } catch {
        // Fallback to in-memory snapshot if DB transiently unavailable
      }
    }
    return this.memorySnapshot;
  }

  async getMarketPrice(): Promise<{
    data: MarketPricePayload;
    dataStatus: DataStatus;
    source: string;
    asOf: string;
    notes: string[];
  }> {
    const now = new Date();
    const sessions = currentSessions(now);
    const dataStatus = await this.computeCurrentDataStatus(now);
    const snapshot = await this.loadSnapshot();
    const notes: string[] = [];

    if (!snapshot || snapshot.last_price === null) {
      if (dataStatus === "NOT_CONFIGURED") {
        notes.push(
          "Configure OANDA_API_TOKEN + OANDA_ACCOUNT_ID or TWELVE_DATA_API_KEY to activate live XAU/USD pricing."
        );
      } else {
        notes.push("No market quote has been polled yet.");
      }

      return {
        data: {
          price: null,
          bid: null,
          ask: null,
          spread: null,
          bid_ask_available: false,
          spread_is_assumed: true,
          forming_candle: null,
          previous_close: null,
          daily_change_abs: null,
          daily_change_pct: null,
          sessions,
          provider: null,
          provider_timestamp: null,
          fetched_at: null,
          age_seconds: null,
          volume: null,
          volume_type: "none",
        },
        dataStatus,
        source: "gateway",
        asOf: now.toISOString(),
        notes,
      };
    }

    const price = Number(snapshot.last_price);
    const bid = snapshot.bid !== null ? Number(snapshot.bid) : null;
    const ask = snapshot.ask !== null ? Number(snapshot.ask) : null;
    const spread = snapshot.spread !== null ? Number(snapshot.spread) : null;
    const previousClose =
      snapshot.previous_close !== null ? Number(snapshot.previous_close) : null;
    const dailyChangeAbs =
      previousClose !== null
        ? Math.round((price - previousClose) * 100_000) / 100_000
        : null;
    const dailyChangePct =
      previousClose !== null && previousClose > 0
        ? Math.round(((price - previousClose) / previousClose) * 10_000) / 100
        : null;

    const formingCandle: FormingCandleSnapshot | null =
      snapshot.forming_timestamp &&
      snapshot.forming_open !== null &&
      snapshot.forming_high !== null &&
      snapshot.forming_low !== null &&
      snapshot.forming_close !== null
        ? {
            timestamp: new Date(snapshot.forming_timestamp).toISOString(),
            open: Number(snapshot.forming_open),
            high: Number(snapshot.forming_high),
            low: Number(snapshot.forming_low),
            close: Number(snapshot.forming_close),
            volume:
              snapshot.forming_volume !== null
                ? Number(snapshot.forming_volume)
                : null,
            is_complete: false,
          }
        : null;

    const fetchedIso = snapshot.fetched_at
      ? new Date(snapshot.fetched_at).toISOString()
      : null;
    const providerIso = snapshot.provider_timestamp
      ? new Date(snapshot.provider_timestamp).toISOString()
      : null;
    const ageSeconds = fetchedIso
      ? Math.max(0, Math.floor((now.getTime() - new Date(fetchedIso).getTime()) / 1000))
      : null;

    if (snapshot.spread_is_assumed) {
      notes.push(
        `Spread uses ASSUMED_SPREAD_USD (${this.config.ASSUMED_SPREAD_USD.toFixed(2)}) because live bid/ask is unavailable.`
      );
    }

    const provider =
      snapshot.source === "oanda" || snapshot.source === "twelvedata"
        ? (snapshot.source as MarketProvider)
        : null;

    return {
      data: {
        price,
        bid,
        ask,
        spread,
        bid_ask_available: bid !== null && ask !== null,
        spread_is_assumed: Boolean(snapshot.spread_is_assumed),
        forming_candle: formingCandle,
        previous_close: previousClose,
        daily_change_abs: dailyChangeAbs,
        daily_change_pct: dailyChangePct,
        sessions,
        provider,
        provider_timestamp: providerIso,
        fetched_at: fetchedIso,
        age_seconds: ageSeconds,
        volume: formingCandle?.volume ?? null,
        volume_type: formingCandle?.volume !== null && formingCandle?.volume !== undefined ? "tick" : "none",
      },
      dataStatus,
      source: provider ?? "gateway",
      asOf: providerIso ?? fetchedIso ?? now.toISOString(),
      notes,
    };
  }

  async getCandles(opts: {
    timeframe: Timeframe;
    limit: number;
    before?: Date;
    after?: Date;
    includeForming: boolean;
  }): Promise<{
    data: MarketCandlesPayload;
    dataStatus: DataStatus;
    notes: string[];
  }> {
    const now = new Date();
    const dataStatus = await this.computeCurrentDataStatus(now);
    const notes: string[] = [];

    let candles: AggregatedCandle[] = [];
    if (!this.pool) {
      notes.push("DATABASE_URL is not configured; zero stored candles available.");
    } else {
      const repo = new MarketCandlesRepository(this.pool);

      if (opts.timeframe === "15min") {
        candles = await repo.queryCandles({
          timeframe: "15min",
          limit: opts.limit,
          before: opts.before,
          after: opts.after,
        });
      } else if (opts.timeframe === "1h" || opts.timeframe === "4h") {
        const multiplier = opts.timeframe === "1h" ? 4 : 16;
        const raw15m = await repo.queryCandles({
          timeframe: "15min",
          limit: Math.min(opts.limit * multiplier + multiplier, 35_000),
          before: opts.before,
          after: opts.after,
        });
        const aggregated = aggregate15mToHtf(raw15m, opts.timeframe, now);
        candles = aggregated.slice(-opts.limit);
        notes.push(
          `Aggregated locally from stored 15min completed candles (${opts.timeframe}).`
        );
      } else {
        // 1d: stored 1d rows + fallback aggregation from 15min for any recent completed day not yet stored
        const stored1d = await repo.queryCandles({
          timeframe: "1d",
          limit: opts.limit,
          before: opts.before,
          after: opts.after,
        });
        const existingTs = new Set(stored1d.map((c) => c.timestamp));
        const recent15m = await repo.queryCandles({
          timeframe: "15min",
          limit: 500,
          before: opts.before,
          after: opts.after,
        });
        const fallback1d = aggregate15mTo1dFallback(recent15m, existingTs, now);
        candles = [...stored1d, ...fallback1d]
          .sort((a, b) => a.timestamp.localeCompare(b.timestamp))
          .slice(-opts.limit);
      }
    }

    let formingCandle: FormingCandleSnapshot | null = null;
    if (opts.includeForming) {
      const priceRes = await this.getMarketPrice();
      formingCandle = priceRes.data.forming_candle;
    }

    return {
      data: {
        timeframe: opts.timeframe,
        candles,
        forming_candle: formingCandle,
        count: candles.length,
      },
      dataStatus,
      notes,
    };
  }

  async getHistory(opts: {
    timeframe: StoredTimeframe;
    start?: Date;
    end?: Date;
    pageSize: number;
    cursor?: Date;
  }): Promise<{
    data: MarketHistoryPayload;
    dataStatus: DataStatus;
    notes: string[];
  }> {
    const now = new Date();
    const dataStatus = await this.computeCurrentDataStatus(now);
    const notes: string[] = [];

    if (!this.pool) {
      notes.push("DATABASE_URL is not configured; history is empty.");
      return {
        data: {
          timeframe: opts.timeframe,
          candles: [],
          gaps: [],
          next_cursor: null,
          page_size: opts.pageSize,
        },
        dataStatus,
        notes,
      };
    }

    const candlesRepo = new MarketCandlesRepository(this.pool);
    const dqRepo = new DataQualityEventsRepository(this.pool);

    const page = await candlesRepo.queryHistoryPage(opts);
    const gapTimestamps = await dqRepo.listOpenMissingInRange(
      opts.timeframe,
      opts.start,
      opts.end
    );

    return {
      data: {
        timeframe: opts.timeframe,
        candles: page.candles,
        gaps: gapTimestamps.map((ts) => ({
          timestamp: ts,
          event_type: "MISSING_CANDLE" as const,
        })),
        next_cursor: page.nextCursor,
        page_size: opts.pageSize,
      },
      dataStatus,
      notes,
    };
  }

  async getMarketStatus(): Promise<MarketStatusPayload> {
    const now = new Date();
    const open = isMarketOpen(now);
    const state = this.manager.getState();
    const dataStatus = await this.computeCurrentDataStatus(now);
    const effectivePoll = getEffectivePollSeconds(
      this.config,
      state.active_provider
    );
    const staleAfter = getEffectiveStaleAfterSeconds(
      this.config,
      state.active_provider
    );
    const credits = await this.budget.getStatus(state.active_provider, now);

    let candles15m = { count: 0, earliest: null as string | null, latest: null as string | null };
    let candles1d = { count: 0, earliest: null as string | null, latest: null as string | null };
    let gaps24h = 0;
    let gaps7d = 0;
    let backfill: BackfillStatus = { ...this.backfillState };

    if (this.pool) {
      try {
        const candlesRepo = new MarketCandlesRepository(this.pool);
        const dqRepo = new DataQualityEventsRepository(this.pool);
        const runsRepo = new IngestionRunsRepository(this.pool);

        const [s15, s1d, g24, g7, latestBf] = await Promise.all([
          candlesRepo.getTimeframeStats("15min"),
          candlesRepo.getTimeframeStats("1d"),
          dqRepo.countOpenGapsSince(new Date(now.getTime() - DAY_MS)),
          dqRepo.countOpenGapsSince(new Date(now.getTime() - 7 * DAY_MS)),
          this.backfillRunning
            ? Promise.resolve(null)
            : runsRepo.getLatestBackfillRun(),
        ]);

        candles15m = s15;
        candles1d = s1d;
        gaps24h = g24;
        gaps7d = g7;

        if (!this.backfillRunning && latestBf) {
          const cursorObj = latestBf.cursor ?? {};
          const rawState = latestBf.status;
          const mappedState: BackfillStatus["state"] =
            rawState === "COMPLETED" ||
            rawState === "FAILED" ||
            rawState === "RUNNING"
              ? rawState
              : "IDLE";
          backfill = {
            state: mappedState,
            progress_pct:
              typeof cursorObj.progress_pct === "number"
                ? cursorObj.progress_pct
                : mappedState === "COMPLETED"
                  ? 100
                  : 0,
            candles_inserted: latestBf.candles_inserted,
            earliest_reached:
              typeof cursorObj.earliest_reached === "string"
                ? cursorObj.earliest_reached
                : null,
            error: latestBf.error,
          };
        }
      } catch (err) {
        this.logger.warn("Failed to query DB metrics for /api/market/status", {
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }

    return {
      server_time: now.toISOString(),
      market_open: open,
      sessions: currentSessions(now),
      next_open: open ? null : nextOpen(now).toISOString(),
      next_close: open ? nextClose(now).toISOString() : null,
      active_provider: state.active_provider,
      fallback_active: state.fallback_active,
      data_status: dataStatus,
      poll_interval_effective_s: effectivePoll,
      stale_after_s: staleAfter,
      last_success_at: state.last_success_at,
      last_error: state.last_error,
      consecutive_failures: state.consecutive_failures,
      circuit_state: state.circuit_state,
      credits,
      candles_15m: candles15m,
      candles_1d: candles1d,
      gaps: {
        last_24h: gaps24h,
        last_7d: gaps7d,
      },
      backfill,
    };
  }

  async getDataQualityEvents(opts: {
    limit: number;
    type?: DataQualityEventType;
  }): Promise<DataQualityEventsPayload> {
    if (!this.pool) {
      return { events: [], count: 0 };
    }
    const repo = new DataQualityEventsRepository(this.pool);
    const events = await repo.listEvents(opts);
    return { events, count: events.length };
  }

  startScheduler(): void {
    if (
      this.config.SCHEDULER_MODE !== "internal" ||
      this.config.NODE_ENV === "test" ||
      this.schedulerTimer
    ) {
      return;
    }

    this.logger.info("Starting internal market data scheduler (15s tick)", {
      active_provider: this.manager.getActiveProviderName(),
      configured: this.manager.isAnyConfigured(),
    });

    // Run an initial non-blocking tick shortly after boot if configured
    if (this.manager.isAnyConfigured()) {
      void this.runTick().catch((err) => {
        this.logger.warn("Initial market tick failed", {
          error: err instanceof Error ? err.message : String(err),
        });
      });
    } else if (this.contextService) {
      void this.contextService.runBackgroundTick(new Date());
    }

    this.schedulerTimer = setInterval(() => {
      if (this.manager.isAnyConfigured()) {
        void this.runTick().catch((err) => {
          this.logger.warn("Scheduled market tick failed", {
            error: err instanceof Error ? err.message : String(err),
          });
        });
      } else if (this.contextService) {
        void this.contextService.runBackgroundTick(new Date());
      }
    }, 15_000);
    this.schedulerTimer.unref?.();
  }

  stopScheduler(): void {
    if (this.schedulerTimer) {
      clearInterval(this.schedulerTimer);
      this.schedulerTimer = null;
    }
  }

  getTradingDayOpen(t: Date = new Date()): Date {
    return currentTradingDayOpen(t);
  }
}
