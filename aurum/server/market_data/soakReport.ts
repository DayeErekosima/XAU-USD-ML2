import type { Pool } from "pg";
import { SYMBOL } from "../../shared/constants.ts";
import type {
  DataStatus,
  MarketProvider,
  SoakMissingByDate,
  SoakReportPayload,
} from "../../shared/contracts.ts";
import { expectedSlots15m } from "./calendar.ts";

const FIFTEEN_MIN_MS = 15 * 60 * 1000;

export interface SoakMetricsInput {
  windowHours: number;
  from: Date;
  to: Date;
  stored15mCandles: number;
  duplicateCount: number;
  invalidOhlcCount: number;
  missingEventsByDate: SoakMissingByDate[];
  revisionCount: number;
  rejectedCount: number;
  p95IngestionLatencyS: number | null;
  candlesWithSpreadCount: number;
  activeProvider: MarketProvider;
  dataStatus: DataStatus;
}

/**
 * Pure soak-report calculation combining NY gold calendar expected slots with
 * observed PostgreSQL metrics. Exported for deterministic unit testing.
 */
export function buildSoakReport(input: SoakMetricsInput): SoakReportPayload {
  const expectedSlots = expectedSlots15m(input.from, input.to).length;
  const coveragePct =
    expectedSlots === 0
      ? 100
      : Math.min(
          100,
          Math.round((input.stored15mCandles / expectedSlots) * 10_000) / 100
        );

  const spreadCoveragePct =
    input.stored15mCandles === 0
      ? 0
      : Math.min(
          100,
          Math.round(
            (input.candlesWithSpreadCount / input.stored15mCandles) * 10_000
          ) / 100
        );

  return {
    window_hours: input.windowHours,
    from: input.from.toISOString(),
    to: input.to.toISOString(),
    expected_15m_slots: expectedSlots,
    stored_15m_candles: input.stored15mCandles,
    coverage_pct: coveragePct,
    duplicate_count: input.duplicateCount,
    invalid_ohlc_count: input.invalidOhlcCount,
    missing_events_by_date: input.missingEventsByDate,
    revision_count: input.revisionCount,
    rejected_count: input.rejectedCount,
    p95_ingestion_latency_s:
      input.p95IngestionLatencyS !== null
        ? Math.round(input.p95IngestionLatencyS * 100) / 100
        : null,
    spread_coverage_pct: spreadCoveragePct,
    active_provider: input.activeProvider,
    data_status: input.dataStatus,
  };
}

/**
 * Queries real PostgreSQL tables (market_candles, data_quality_events) over
 * the trailing `windowHours` (1..720) to produce an honest Data Integrity Soak Report.
 */
export async function computeSoakReport(params: {
  pool: Pool | null;
  windowHours: number;
  activeProvider: MarketProvider;
  dataStatus: DataStatus;
  now?: Date;
}): Promise<SoakReportPayload> {
  const now = params.now ?? new Date();
  const to = new Date(
    Math.floor(now.getTime() / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS
  );
  const from = new Date(to.getTime() - params.windowHours * 3600 * 1000);

  if (!params.pool) {
    return buildSoakReport({
      windowHours: params.windowHours,
      from,
      to,
      stored15mCandles: 0,
      duplicateCount: 0,
      invalidOhlcCount: 0,
      missingEventsByDate: [],
      revisionCount: 0,
      rejectedCount: 0,
      p95IngestionLatencyS: null,
      candlesWithSpreadCount: 0,
      activeProvider: params.activeProvider,
      dataStatus: params.dataStatus,
    });
  }

  const fromIso = from.toISOString();
  const toIso = to.toISOString();

  const [candleStatsRes, missingByDateRes, dqCountsRes] = await Promise.all([
    params.pool.query<{
      total_rows: string;
      distinct_rows: string;
      invalid_ohlc: string;
      spread_rows: string;
      p95_latency_s: string | null;
    }>(
      `SELECT
         COUNT(*)::text AS total_rows,
         COUNT(DISTINCT timestamp)::text AS distinct_rows,
         COUNT(*) FILTER (
           WHERE open <= 0 OR high <= 0 OR low <= 0 OR close <= 0
              OR high < GREATEST(open, close)
              OR low > LEAST(open, close)
              OR high < low
         )::text AS invalid_ohlc,
         COUNT(*) FILTER (WHERE spread_close IS NOT NULL)::text AS spread_rows,
         percentile_cont(0.95) WITHIN GROUP (
           ORDER BY GREATEST(0, EXTRACT(EPOCH FROM (created_at - (timestamp + INTERVAL '15 minutes'))))
         )::text AS p95_latency_s
       FROM market_candles
       WHERE symbol = $1
         AND timeframe = '15min'
         AND timestamp >= $2
         AND timestamp < $3`,
      [SYMBOL, fromIso, toIso]
    ),
    params.pool.query<{ day: string; cnt: string }>(
      `SELECT
         to_char(candle_timestamp AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS day,
         COUNT(*)::text AS cnt
       FROM data_quality_events
       WHERE symbol = $1
         AND event_type = 'MISSING_CANDLE'
         AND resolved_at IS NULL
         AND candle_timestamp >= $2
         AND candle_timestamp < $3
       GROUP BY 1
       ORDER BY 1 ASC`,
      [SYMBOL, fromIso, toIso]
    ),
    params.pool.query<{
      revision_count: string;
      rejected_count: string;
    }>(
      `SELECT
         COUNT(*) FILTER (WHERE event_type = 'REVISION')::text AS revision_count,
         COUNT(*) FILTER (WHERE event_type = 'REJECTED_CANDLE')::text AS rejected_count
       FROM data_quality_events
       WHERE symbol = $1
         AND detected_at >= $2
         AND detected_at <= $3`,
      [SYMBOL, fromIso, now.toISOString()]
    ),
  ]);

  const cRow = candleStatsRes.rows[0];
  const totalRows = Number(cRow?.total_rows ?? 0);
  const distinctRows = Number(cRow?.distinct_rows ?? 0);
  const invalidOhlc = Number(cRow?.invalid_ohlc ?? 0);
  const spreadRows = Number(cRow?.spread_rows ?? 0);
  const p95Raw = cRow?.p95_latency_s;
  const p95Latency =
    p95Raw !== null && p95Raw !== undefined && Number.isFinite(Number(p95Raw))
      ? Number(p95Raw)
      : null;

  const missingEventsByDate: SoakMissingByDate[] = missingByDateRes.rows.map(
    (r) => ({
      date: r.day,
      count: Number(r.cnt),
    })
  );

  const dqRow = dqCountsRes.rows[0];

  return buildSoakReport({
    windowHours: params.windowHours,
    from,
    to,
    stored15mCandles: distinctRows,
    duplicateCount: Math.max(0, totalRows - distinctRows),
    invalidOhlcCount: invalidOhlc,
    missingEventsByDate,
    revisionCount: Number(dqRow?.revision_count ?? 0),
    rejectedCount: Number(dqRow?.rejected_count ?? 0),
    p95IngestionLatencyS: p95Latency,
    candlesWithSpreadCount: spreadRows,
    activeProvider: params.activeProvider,
    dataStatus: params.dataStatus,
  });
}
