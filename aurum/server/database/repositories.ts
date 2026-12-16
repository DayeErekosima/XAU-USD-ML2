import type { Pool, PoolClient } from "pg";
import type {
  AurumSymbol,
  Candle,
  DataQualityEventItem,
  DataQualityEventType,
  DataStatus,
  DatabaseHealth,
  MarketProvider,
  StoredTimeframe,
  TimeframeInventoryStats,
  VolumeType,
} from "../../shared/contracts.ts";
import { SYMBOL } from "../../shared/constants.ts";
import { getAppliedMigrations } from "./migrations.ts";

export interface CandleInsertRow {
  symbol: AurumSymbol;
  timeframe: StoredTimeframe;
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  spread_close: number | null;
  volume: number | null;
  volume_type: VolumeType;
  data_source: MarketProvider;
}

export interface MarketSnapshotRow {
  symbol: AurumSymbol;
  last_price: string | null;
  bid: string | null;
  ask: string | null;
  spread: string | null;
  spread_is_assumed: boolean;
  forming_open: string | null;
  forming_high: string | null;
  forming_low: string | null;
  forming_close: string | null;
  forming_volume: string | null;
  forming_timestamp: string | null;
  previous_close: string | null;
  provider_timestamp: string | null;
  fetched_at: string | null;
  source: string | null;
  data_status: string;
  updated_at: string;
}

export interface SnapshotUpsertInput {
  last_price: number | null;
  bid: number | null;
  ask: number | null;
  spread: number | null;
  spread_is_assumed: boolean;
  forming_open: number | null;
  forming_high: number | null;
  forming_low: number | null;
  forming_close: number | null;
  forming_volume: number | null;
  forming_timestamp: string | null;
  previous_close: number | null;
  provider_timestamp: string | null;
  fetched_at: string | null;
  source: string | null;
  data_status: DataStatus;
}

export interface InsertCandlesBatchResult {
  inserted: number;
  duplicates: number;
  revisions: Array<{
    timestamp: string;
    timeframe: StoredTimeframe;
    provider: MarketProvider;
    stored: { open: number; high: number; low: number; close: number };
    incoming: { open: number; high: number; low: number; close: number };
  }>;
}

interface RawCandleDbRow {
  symbol: AurumSymbol;
  timeframe: StoredTimeframe;
  timestamp: Date | string;
  open: string;
  high: string;
  low: string;
  close: string;
  spread_close: string | null;
  volume: string | null;
  volume_type: VolumeType;
  data_source: MarketProvider;
}

function toIso(val: Date | string): string {
  return val instanceof Date ? val.toISOString() : new Date(val).toISOString();
}

function mapDbCandle(row: RawCandleDbRow): Candle {
  return {
    symbol: row.symbol,
    timeframe: row.timeframe,
    timestamp: toIso(row.timestamp),
    open: Number(row.open),
    high: Number(row.high),
    low: Number(row.low),
    close: Number(row.close),
    spread_close: row.spread_close !== null ? Number(row.spread_close) : null,
    volume: row.volume !== null ? Number(row.volume) : null,
    volume_type: row.volume_type,
    data_source: row.data_source,
    is_complete: true,
  };
}

type Queryable = Pick<Pool, "query"> | Pick<PoolClient, "query">;

const REVISION_TOLERANCE = 1e-4;

export class MarketCandlesRepository {
  constructor(private readonly db: Queryable) {}

  async insertCompletedCandle(row: CandleInsertRow): Promise<{ id: string }> {
    const result = await this.db.query<{ id: string }>(
      `INSERT INTO market_candles (
         symbol, timeframe, timestamp, open, high, low, close,
         spread_close, volume, volume_type, data_source
       ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
       RETURNING id`,
      [
        row.symbol,
        row.timeframe,
        row.timestamp,
        row.open,
        row.high,
        row.low,
        row.close,
        row.spread_close,
        row.volume,
        row.volume_type,
        row.data_source,
      ]
    );
    const inserted = result.rows[0];
    if (!inserted) {
      throw new Error("Candle insert did not return an id");
    }
    return inserted;
  }

  /**
   * Idempotently inserts validated completed candles using batched UNNEST inserts
   * (500 rows/chunk) with ON CONFLICT DO NOTHING. For duplicates from the same
   * provider, compares OHLC and records REVISION anomalies when any field differs
   * by > 1e-4 without overwriting stored history.
   */
  async insertCandlesIdempotent(
    rows: readonly CandleInsertRow[]
  ): Promise<InsertCandlesBatchResult> {
    if (rows.length === 0) {
      return { inserted: 0, duplicates: 0, revisions: [] };
    }

    const CHUNK_SIZE = 500;
    let inserted = 0;
    let duplicates = 0;
    const revisions: InsertCandlesBatchResult["revisions"] = [];

    for (let offset = 0; offset < rows.length; offset += CHUNK_SIZE) {
      const chunk = rows.slice(offset, offset + CHUNK_SIZE);

      const symbols: string[] = [];
      const timeframes: string[] = [];
      const timestamps: string[] = [];
      const opens: number[] = [];
      const highs: number[] = [];
      const lows: number[] = [];
      const closes: number[] = [];
      const spreads: Array<number | null> = [];
      const volumes: Array<number | null> = [];
      const volumeTypes: string[] = [];
      const dataSources: string[] = [];

      for (const row of chunk) {
        symbols.push(row.symbol);
        timeframes.push(row.timeframe);
        timestamps.push(row.timestamp);
        opens.push(row.open);
        highs.push(row.high);
        lows.push(row.low);
        closes.push(row.close);
        spreads.push(row.spread_close);
        volumes.push(row.volume);
        volumeTypes.push(row.volume_type);
        dataSources.push(row.data_source);
      }

      const res = await this.db.query<{
        timeframe: StoredTimeframe;
        timestamp: Date | string;
      }>(
        `INSERT INTO market_candles (
           symbol, timeframe, timestamp, open, high, low, close,
           spread_close, volume, volume_type, data_source
         )
         SELECT * FROM UNNEST(
           $1::text[],
           $2::text[],
           $3::timestamptz[],
           $4::numeric[],
           $5::numeric[],
           $6::numeric[],
           $7::numeric[],
           $8::numeric[],
           $9::numeric[],
           $10::text[],
           $11::text[]
         )
         ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING
         RETURNING timeframe, timestamp`,
        [
          symbols,
          timeframes,
          timestamps,
          opens,
          highs,
          lows,
          closes,
          spreads,
          volumes,
          volumeTypes,
          dataSources,
        ]
      );

      const insertedKeys = new Set(
        res.rows.map((r) => `${r.timeframe}|${toIso(r.timestamp)}`)
      );
      inserted += insertedKeys.size;

      const duplicateRows = chunk.filter(
        (r) => !insertedKeys.has(`${r.timeframe}|${toIso(r.timestamp)}`)
      );
      duplicates += duplicateRows.length;

      if (duplicateRows.length > 0) {
        const dupTimeframes = duplicateRows.map((r) => r.timeframe);
        const dupTimestamps = duplicateRows.map((r) => r.timestamp);

        const existingRes = await this.db.query<{
          timeframe: StoredTimeframe;
          timestamp: Date | string;
          open: string;
          high: string;
          low: string;
          close: string;
          data_source: MarketProvider;
        }>(
          `SELECT mc.timeframe, mc.timestamp, mc.open, mc.high, mc.low, mc.close, mc.data_source
           FROM market_candles mc
           JOIN UNNEST($2::text[], $3::timestamptz[]) AS d(tf, ts)
             ON mc.timeframe = d.tf AND mc.timestamp = d.ts
           WHERE mc.symbol = $1`,
          [SYMBOL, dupTimeframes, dupTimestamps]
        );

        const existingMap = new Map(
          existingRes.rows.map((r) => [
            `${r.timeframe}|${toIso(r.timestamp)}`,
            r,
          ])
        );

        for (const row of duplicateRows) {
          const existing = existingMap.get(
            `${row.timeframe}|${toIso(row.timestamp)}`
          );
          if (existing && existing.data_source === row.data_source) {
            const sOpen = Number(existing.open);
            const sHigh = Number(existing.high);
            const sLow = Number(existing.low);
            const sClose = Number(existing.close);
            const diverged =
              Math.abs(sOpen - row.open) > REVISION_TOLERANCE ||
              Math.abs(sHigh - row.high) > REVISION_TOLERANCE ||
              Math.abs(sLow - row.low) > REVISION_TOLERANCE ||
              Math.abs(sClose - row.close) > REVISION_TOLERANCE;

            if (diverged) {
              revisions.push({
                timestamp: row.timestamp,
                timeframe: row.timeframe,
                provider: row.data_source,
                stored: { open: sOpen, high: sHigh, low: sLow, close: sClose },
                incoming: {
                  open: row.open,
                  high: row.high,
                  low: row.low,
                  close: row.close,
                },
              });
            }
          }
        }
      }
    }

    return { inserted, duplicates, revisions };
  }

  async countByTimeframe(timeframe: StoredTimeframe): Promise<number> {
    const result = await this.db.query<{ count: string }>(
      `SELECT COUNT(*)::text AS count
       FROM market_candles
       WHERE symbol = $1 AND timeframe = $2`,
      [SYMBOL, timeframe]
    );
    return Number(result.rows[0]?.count ?? 0);
  }

  async getTimeframeStats(
    timeframe: StoredTimeframe
  ): Promise<TimeframeInventoryStats> {
    const result = await this.db.query<{
      count: string;
      earliest: Date | string | null;
      latest: Date | string | null;
    }>(
      `SELECT COUNT(*)::text AS count,
              MIN(timestamp) AS earliest,
              MAX(timestamp) AS latest
       FROM market_candles
       WHERE symbol = $1 AND timeframe = $2`,
      [SYMBOL, timeframe]
    );
    const row = result.rows[0];
    return {
      count: Number(row?.count ?? 0),
      earliest: row?.earliest ? toIso(row.earliest) : null,
      latest: row?.latest ? toIso(row.latest) : null,
    };
  }

  async queryCandles(opts: {
    timeframe: StoredTimeframe;
    limit: number;
    before?: Date;
    after?: Date;
  }): Promise<Candle[]> {
    const params: unknown[] = [SYMBOL, opts.timeframe];
    const clauses: string[] = ["symbol = $1", "timeframe = $2"];

    if (opts.before) {
      params.push(opts.before.toISOString());
      clauses.push(`timestamp < $${params.length}`);
    }
    if (opts.after) {
      params.push(opts.after.toISOString());
      clauses.push(`timestamp > $${params.length}`);
    }

    params.push(opts.limit);
    const limitParam = `$${params.length}`;

    const res = await this.db.query<RawCandleDbRow>(
      `SELECT symbol, timeframe, timestamp, open, high, low, close,
              spread_close, volume, volume_type, data_source
       FROM market_candles
       WHERE ${clauses.join(" AND ")}
       ORDER BY timestamp DESC
       LIMIT ${limitParam}`,
      params
    );

    return res.rows.map(mapDbCandle).reverse();
  }

  async queryHistoryPage(opts: {
    timeframe: StoredTimeframe;
    start?: Date;
    end?: Date;
    cursor?: Date;
    pageSize: number;
  }): Promise<{ candles: Candle[]; nextCursor: string | null }> {
    const params: unknown[] = [SYMBOL, opts.timeframe];
    const clauses: string[] = ["symbol = $1", "timeframe = $2"];

    if (opts.start) {
      params.push(opts.start.toISOString());
      clauses.push(`timestamp >= $${params.length}`);
    }
    if (opts.end) {
      params.push(opts.end.toISOString());
      clauses.push(`timestamp <= $${params.length}`);
    }
    if (opts.cursor) {
      params.push(opts.cursor.toISOString());
      clauses.push(`timestamp > $${params.length}`);
    }

    params.push(opts.pageSize + 1);
    const limitParam = `$${params.length}`;

    const res = await this.db.query<RawCandleDbRow>(
      `SELECT symbol, timeframe, timestamp, open, high, low, close,
              spread_close, volume, volume_type, data_source
       FROM market_candles
       WHERE ${clauses.join(" AND ")}
       ORDER BY timestamp ASC
       LIMIT ${limitParam}`,
      params
    );

    const hasMore = res.rows.length > opts.pageSize;
    const slice = hasMore ? res.rows.slice(0, opts.pageSize) : res.rows;
    const candles = slice.map(mapDbCandle);
    const last = candles[candles.length - 1];

    return {
      candles,
      nextCursor: hasMore && last ? last.timestamp : null,
    };
  }

  async getTimestampsInRange(
    timeframe: StoredTimeframe,
    from: Date,
    to: Date
  ): Promise<Set<string>> {
    const res = await this.db.query<{ timestamp: Date | string }>(
      `SELECT timestamp
       FROM market_candles
       WHERE symbol = $1
         AND timeframe = $2
         AND timestamp >= $3
         AND timestamp < $4`,
      [SYMBOL, timeframe, from.toISOString(), to.toISOString()]
    );
    return new Set(res.rows.map((r) => toIso(r.timestamp)));
  }

  async getLatestCandle(timeframe: StoredTimeframe): Promise<Candle | null> {
    const res = await this.db.query<RawCandleDbRow>(
      `SELECT symbol, timeframe, timestamp, open, high, low, close,
              spread_close, volume, volume_type, data_source
       FROM market_candles
       WHERE symbol = $1 AND timeframe = $2
       ORDER BY timestamp DESC
       LIMIT 1`,
      [SYMBOL, timeframe]
    );
    const row = res.rows[0];
    return row ? mapDbCandle(row) : null;
  }
}

export class MarketSnapshotRepository {
  constructor(private readonly db: Queryable) {}

  async getSnapshot(): Promise<MarketSnapshotRow | null> {
    const result = await this.db.query<MarketSnapshotRow>(
      `SELECT symbol, last_price, bid, ask, spread, spread_is_assumed,
              forming_open, forming_high, forming_low, forming_close,
              forming_volume, forming_timestamp, previous_close,
              provider_timestamp, fetched_at, source, data_status, updated_at
       FROM market_snapshot
       WHERE symbol = $1`,
      [SYMBOL]
    );
    return result.rows[0] ?? null;
  }

  async upsertSnapshot(input: SnapshotUpsertInput): Promise<void> {
    await this.db.query(
      `INSERT INTO market_snapshot (
         symbol, last_price, bid, ask, spread, spread_is_assumed,
         forming_open, forming_high, forming_low, forming_close,
         forming_volume, forming_timestamp, previous_close,
         provider_timestamp, fetched_at, source, data_status, updated_at
       ) VALUES (
         $1, $2, $3, $4, $5, $6,
         $7, $8, $9, $10,
         $11, $12, $13,
         $14, $15, $16, $17, now()
       )
       ON CONFLICT (symbol)
       DO UPDATE SET
         last_price = COALESCE(EXCLUDED.last_price, market_snapshot.last_price),
         bid = EXCLUDED.bid,
         ask = EXCLUDED.ask,
         spread = EXCLUDED.spread,
         spread_is_assumed = EXCLUDED.spread_is_assumed,
         forming_open = COALESCE(EXCLUDED.forming_open, market_snapshot.forming_open),
         forming_high = COALESCE(EXCLUDED.forming_high, market_snapshot.forming_high),
         forming_low = COALESCE(EXCLUDED.forming_low, market_snapshot.forming_low),
         forming_close = COALESCE(EXCLUDED.forming_close, market_snapshot.forming_close),
         forming_volume = COALESCE(EXCLUDED.forming_volume, market_snapshot.forming_volume),
         forming_timestamp = COALESCE(EXCLUDED.forming_timestamp, market_snapshot.forming_timestamp),
         previous_close = COALESCE(EXCLUDED.previous_close, market_snapshot.previous_close),
         provider_timestamp = COALESCE(EXCLUDED.provider_timestamp, market_snapshot.provider_timestamp),
         fetched_at = COALESCE(EXCLUDED.fetched_at, market_snapshot.fetched_at),
         source = COALESCE(EXCLUDED.source, market_snapshot.source),
         data_status = EXCLUDED.data_status,
         updated_at = now()`,
      [
        SYMBOL,
        input.last_price,
        input.bid,
        input.ask,
        input.spread,
        input.spread_is_assumed,
        input.forming_open,
        input.forming_high,
        input.forming_low,
        input.forming_close,
        input.forming_volume,
        input.forming_timestamp,
        input.previous_close,
        input.provider_timestamp,
        input.fetched_at,
        input.source,
        input.data_status,
      ]
    );
  }

  async markStatus(dataStatus: DataStatus): Promise<void> {
    await this.db.query(
      `INSERT INTO market_snapshot (symbol, data_status, updated_at)
       VALUES ($1, $2, now())
       ON CONFLICT (symbol)
       DO UPDATE SET data_status = EXCLUDED.data_status, updated_at = now()`,
      [SYMBOL, dataStatus]
    );
  }
}

export class IngestionRunsRepository {
  constructor(private readonly db: Queryable) {}

  async createRun(input: {
    provider: string;
    timeframe: string;
    kind: "poll" | "candle_close" | "backfill" | "gap_repair" | "stream";
    requested_from?: Date | null;
    requested_to?: Date | null;
    cursor?: Record<string, unknown> | null;
  }): Promise<number> {
    const res = await this.db.query<{ id: string }>(
      `INSERT INTO ingestion_runs (
         provider, timeframe, kind, started_at, status,
         requested_from, requested_to, candles_received, candles_inserted,
         candles_duplicate, candles_rejected, credits_used, cursor
       ) VALUES ($1, $2, $3, now(), 'RUNNING', $4, $5, 0, 0, 0, 0, 0, $6)
       RETURNING id`,
      [
        input.provider,
        input.timeframe,
        input.kind,
        input.requested_from ? input.requested_from.toISOString() : null,
        input.requested_to ? input.requested_to.toISOString() : null,
        input.cursor ? JSON.stringify(input.cursor) : null,
      ]
    );
    return Number(res.rows[0]?.id ?? 0);
  }

  async updateRun(
    id: number,
    patch: {
      status?: string;
      finished?: boolean;
      candles_received?: number;
      candles_inserted?: number;
      candles_duplicate?: number;
      candles_rejected?: number;
      credits_used?: number;
      error?: string | null;
      cursor?: Record<string, unknown> | null;
    }
  ): Promise<void> {
    await this.db.query(
      `UPDATE ingestion_runs
       SET status = COALESCE($2, status),
           finished_at = CASE WHEN $3::boolean THEN now() ELSE finished_at END,
           candles_received = COALESCE($4, candles_received),
           candles_inserted = COALESCE($5, candles_inserted),
           candles_duplicate = COALESCE($6, candles_duplicate),
           candles_rejected = COALESCE($7, candles_rejected),
           credits_used = COALESCE($8, credits_used),
           error = COALESCE($9, error),
           cursor = COALESCE($10::jsonb, cursor)
       WHERE id = $1`,
      [
        id,
        patch.status ?? null,
        Boolean(patch.finished),
        patch.candles_received ?? null,
        patch.candles_inserted ?? null,
        patch.candles_duplicate ?? null,
        patch.candles_rejected ?? null,
        patch.credits_used ?? null,
        patch.error ?? null,
        patch.cursor ? JSON.stringify(patch.cursor) : null,
      ]
    );
  }

  async getLatestRun(): Promise<Record<string, unknown> | null> {
    const result = await this.db.query<Record<string, unknown>>(
      `SELECT id, provider, timeframe, kind, started_at, finished_at, status,
              candles_received, candles_inserted, candles_duplicate, candles_rejected,
              credits_used, error, cursor
       FROM ingestion_runs
       ORDER BY started_at DESC NULLS LAST, id DESC
       LIMIT 1`
    );
    return result.rows[0] ?? null;
  }

  async getLatestBackfillRun(): Promise<{
    id: number;
    status: string;
    candles_inserted: number;
    error: string | null;
    cursor: Record<string, unknown> | null;
  } | null> {
    const result = await this.db.query<{
      id: string;
      status: string;
      candles_inserted: number;
      error: string | null;
      cursor: Record<string, unknown> | null;
    }>(
      `SELECT id, status, candles_inserted, error, cursor
       FROM ingestion_runs
       WHERE kind = 'backfill'
       ORDER BY started_at DESC NULLS LAST, id DESC
       LIMIT 1`
    );
    const row = result.rows[0];
    if (!row) return null;
    return {
      id: Number(row.id),
      status: row.status ?? "IDLE",
      candles_inserted: Number(row.candles_inserted ?? 0),
      error: row.error,
      cursor: row.cursor,
    };
  }
}

export class DataQualityEventsRepository {
  constructor(private readonly db: Queryable) {}

  async logEvent(input: {
    timeframe?: string | null;
    event_type: DataQualityEventType;
    candle_timestamp?: string | null;
    details?: Record<string, unknown> | null;
  }): Promise<void> {
    await this.db.query(
      `INSERT INTO data_quality_events (
         symbol, timeframe, event_type, candle_timestamp, details, detected_at
       ) VALUES ($1, $2, $3, $4, $5::jsonb, now())`,
      [
        SYMBOL,
        input.timeframe ?? null,
        input.event_type,
        input.candle_timestamp ?? null,
        input.details ? JSON.stringify(input.details) : null,
      ]
    );
  }

  async logMissingCandleDedup(
    timeframe: StoredTimeframe,
    candleTimestamp: string,
    details?: Record<string, unknown>
  ): Promise<void> {
    await this.db.query(
      `INSERT INTO data_quality_events (
         symbol, timeframe, event_type, candle_timestamp, details, detected_at
       ) VALUES ($1, $2, 'MISSING_CANDLE', $3, $4::jsonb, now())
       ON CONFLICT (symbol, timeframe, candle_timestamp)
       WHERE event_type = 'MISSING_CANDLE' AND resolved_at IS NULL
       DO NOTHING`,
      [
        SYMBOL,
        timeframe,
        candleTimestamp,
        details ? JSON.stringify(details) : null,
      ]
    );
  }

  async resolveMissingCandles(
    timeframe: StoredTimeframe,
    timestamps: readonly string[]
  ): Promise<number> {
    if (timestamps.length === 0) return 0;
    const res = await this.db.query(
      `UPDATE data_quality_events
       SET resolved_at = now()
       WHERE symbol = $1
         AND timeframe = $2
         AND event_type = 'MISSING_CANDLE'
         AND resolved_at IS NULL
         AND candle_timestamp = ANY($3::timestamptz[])`,
      [SYMBOL, timeframe, timestamps]
    );
    return res.rowCount ?? 0;
  }

  async countOpenEvents(): Promise<number> {
    const result = await this.db.query<{ count: string }>(
      `SELECT COUNT(*)::text AS count
       FROM data_quality_events
       WHERE symbol = $1 AND resolved_at IS NULL`,
      [SYMBOL]
    );
    return Number(result.rows[0]?.count ?? 0);
  }

  async countOpenGapsSince(since: Date): Promise<number> {
    const result = await this.db.query<{ count: string }>(
      `SELECT COUNT(*)::text AS count
       FROM data_quality_events
       WHERE symbol = $1
         AND event_type = 'MISSING_CANDLE'
         AND resolved_at IS NULL
         AND candle_timestamp >= $2`,
      [SYMBOL, since.toISOString()]
    );
    return Number(result.rows[0]?.count ?? 0);
  }

  async listOpenMissingInRange(
    timeframe: StoredTimeframe,
    start?: Date,
    end?: Date
  ): Promise<string[]> {
    const params: unknown[] = [SYMBOL, timeframe];
    const clauses = [
      "symbol = $1",
      "timeframe = $2",
      "event_type = 'MISSING_CANDLE'",
      "resolved_at IS NULL",
    ];
    if (start) {
      params.push(start.toISOString());
      clauses.push(`candle_timestamp >= $${params.length}`);
    }
    if (end) {
      params.push(end.toISOString());
      clauses.push(`candle_timestamp <= $${params.length}`);
    }
    const res = await this.db.query<{ candle_timestamp: Date | string }>(
      `SELECT candle_timestamp
       FROM data_quality_events
       WHERE ${clauses.join(" AND ")}
       ORDER BY candle_timestamp ASC`,
      params
    );
    return res.rows.map((r) => toIso(r.candle_timestamp));
  }

  async listEvents(opts: {
    limit: number;
    type?: DataQualityEventType;
  }): Promise<DataQualityEventItem[]> {
    const params: unknown[] = [SYMBOL];
    const clauses: string[] = ["symbol = $1"];
    if (opts.type) {
      params.push(opts.type);
      clauses.push(`event_type = $${params.length}`);
    }
    params.push(opts.limit);

    const res = await this.db.query<{
      id: string;
      symbol: string;
      timeframe: string | null;
      event_type: DataQualityEventType;
      candle_timestamp: Date | string | null;
      details: Record<string, unknown> | null;
      detected_at: Date | string;
      resolved_at: Date | string | null;
    }>(
      `SELECT id, symbol, timeframe, event_type, candle_timestamp, details, detected_at, resolved_at
       FROM data_quality_events
       WHERE ${clauses.join(" AND ")}
       ORDER BY detected_at DESC, id DESC
       LIMIT $${params.length}`,
      params
    );

    return res.rows.map((row) => ({
      id: Number(row.id),
      symbol: row.symbol,
      timeframe: row.timeframe,
      event_type: row.event_type,
      candle_timestamp: row.candle_timestamp ? toIso(row.candle_timestamp) : null,
      details: row.details,
      detected_at: toIso(row.detected_at),
      resolved_at: row.resolved_at ? toIso(row.resolved_at) : null,
    }));
  }
}

export class ProviderUsageRepository {
  constructor(private readonly db: Queryable) {}

  async getTodayUsage(
    provider: MarketProvider
  ): Promise<{ credits_used: number; requests: number } | null> {
    const result = await this.db.query<{
      credits_used: number;
      requests: number;
    }>(
      `SELECT credits_used, requests
       FROM provider_usage
       WHERE provider = $1 AND usage_date = CURRENT_DATE`,
      [provider]
    );
    return result.rows[0] ?? null;
  }
}

export async function checkDatabaseHealth(
  pool: Pool | null,
  redact: (s: string) => string
): Promise<DatabaseHealth> {
  if (!pool) {
    return {
      status: "NOT_CONFIGURED",
      latency_ms: null,
      migrations_applied: [],
    };
  }

  const startedAt = performance.now();
  try {
    await pool.query("SELECT 1");
    const latencyMs = Math.round((performance.now() - startedAt) * 100) / 100;
    const migrationsApplied = await getAppliedMigrations(pool);
    return {
      status: "CONNECTED",
      latency_ms: latencyMs,
      migrations_applied: migrationsApplied,
    };
  } catch (err) {
    const message =
      err instanceof Error ? redact(err.message) : "Database connection failed";
    return {
      status: "UNAVAILABLE",
      latency_ms: null,
      migrations_applied: [],
      error: message,
    };
  }
}
