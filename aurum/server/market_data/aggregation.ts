import { SYMBOL } from "../../shared/constants.ts";
import type {
  AggregatedCandle,
  Candle,
} from "../../shared/contracts.ts";
import { currentTradingDayOpen, getNyParts, nyLocalToUtc } from "./calendar.ts";

const HOUR_MS = 60 * 60 * 1000;
const FOUR_HOUR_MS = 4 * HOUR_MS;

function floorToUtcBucket(dateMs: number, bucketMs: number): number {
  return Math.floor(dateMs / bucketMs) * bucketMs;
}

function buildAggregatedBar(
  timeframe: "1h" | "4h" | "1d",
  bucketStartIso: string,
  bars: Candle[],
  expectedConstituents: number
): AggregatedCandle {
  const sorted = [...bars].sort((a, b) =>
    a.timestamp.localeCompare(b.timestamp)
  );
  const first = sorted[0]!;
  const last = sorted[sorted.length - 1]!;

  let high = first.high;
  let low = first.low;
  let totalVolume = 0;
  let allHaveTickVolume = true;

  for (const bar of sorted) {
    if (bar.high > high) high = bar.high;
    if (bar.low < low) low = bar.low;
    if (bar.volume_type === "tick" && bar.volume !== null) {
      totalVolume += bar.volume;
    } else {
      allHaveTickVolume = false;
    }
  }

  return {
    symbol: SYMBOL,
    timeframe,
    timestamp: bucketStartIso,
    open: first.open,
    high,
    low,
    close: last.close,
    spread_close: last.spread_close,
    volume: allHaveTickVolume ? totalVolume : null,
    volume_type: allHaveTickVolume ? "tick" : "none",
    data_source: last.data_source,
    is_complete: true,
    constituents: sorted.length,
    partial: sorted.length < expectedConstituents,
  };
}

/**
 * Deterministically aggregates completed `15min` candles into UTC-aligned `1h` or `4h`
 * candles (`00:00`, `04:00`, `08:00`, `12:00`, `16:00`, `20:00` UTC for 4h).
 * Only completed buckets (`bucketEnd <= now`) are returned. Never fabricates missing bars.
 */
export function aggregate15mToHtf(
  candles15m: readonly Candle[],
  targetTimeframe: "1h" | "4h",
  now: Date = new Date()
): AggregatedCandle[] {
  const bucketMs = targetTimeframe === "1h" ? HOUR_MS : FOUR_HOUR_MS;
  const expectedConstituents = targetTimeframe === "1h" ? 4 : 16;
  const buckets = new Map<number, Candle[]>();

  for (const bar of candles15m) {
    if (bar.timeframe !== "15min" || !bar.is_complete) continue;
    const ms = new Date(bar.timestamp).getTime();
    if (Number.isNaN(ms)) continue;
    const bucketStart = floorToUtcBucket(ms, bucketMs);
    const list = buckets.get(bucketStart);
    if (list) {
      list.push(bar);
    } else {
      buckets.set(bucketStart, [bar]);
    }
  }

  const nowMs = now.getTime();
  const result: AggregatedCandle[] = [];

  const sortedStarts = Array.from(buckets.keys()).sort((a, b) => a - b);
  for (const bucketStart of sortedStarts) {
    const bucketEnd = bucketStart + bucketMs;
    if (bucketEnd > nowMs) {
      continue;
    }
    const bars = buckets.get(bucketStart);
    if (!bars || bars.length === 0) continue;
    result.push(
      buildAggregatedBar(
        targetTimeframe,
        new Date(bucketStart).toISOString(),
        bars,
        expectedConstituents
      )
    );
  }

  return result;
}

function nextNyTradingDayBoundary(dayOpenUtc: Date): Date {
  const ny = getNyParts(dayOpenUtc);
  const nextCal = new Date(Date.UTC(ny.year, ny.month - 1, ny.day + 1));
  return nyLocalToUtc(
    nextCal.getUTCFullYear(),
    nextCal.getUTCMonth() + 1,
    nextCal.getUTCDate(),
    17,
    0,
    0
  );
}

/**
 * Fallback 1d aggregation from stored `15min` candles along 17:00 America/New_York
 * session boundaries for any recently completed trading day not yet stored in `timeframe='1d'`.
 */
export function aggregate15mTo1dFallback(
  candles15m: readonly Candle[],
  stored1dTimestamps: ReadonlySet<string>,
  now: Date = new Date()
): AggregatedCandle[] {
  const buckets = new Map<string, Candle[]>();

  for (const bar of candles15m) {
    if (bar.timeframe !== "15min" || !bar.is_complete) continue;
    const barDate = new Date(bar.timestamp);
    if (Number.isNaN(barDate.getTime())) continue;
    const dayOpen = currentTradingDayOpen(barDate);
    const key = dayOpen.toISOString();
    if (stored1dTimestamps.has(key)) continue;

    const list = buckets.get(key);
    if (list) {
      list.push(bar);
    } else {
      buckets.set(key, [bar]);
    }
  }

  const nowMs = now.getTime();
  const result: AggregatedCandle[] = [];

  for (const [openIso, bars] of Array.from(buckets.entries()).sort((a, b) =>
    a[0].localeCompare(b[0])
  )) {
    const closeBoundary = nextNyTradingDayBoundary(new Date(openIso));
    if (closeBoundary.getTime() > nowMs) {
      continue; // Trading day still forming
    }
    // 23 open hours per standard Mon-Thu trading day (92 x 15m bars)
    result.push(buildAggregatedBar("1d", openIso, bars, 92));
  }

  return result;
}
