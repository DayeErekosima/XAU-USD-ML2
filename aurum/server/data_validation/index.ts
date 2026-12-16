import { SYMBOL } from "../../shared/constants.ts";
import type {
  Candle,
  MarketProvider,
  StoredTimeframe,
  VolumeType,
} from "../../shared/contracts.ts";

export interface CandleValidationInput {
  symbol: string;
  timeframe: string;
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  spread_close: number | null;
  volume: number | null;
  volume_type: VolumeType;
  data_source: MarketProvider;
  is_complete: boolean;
}

export interface CandleValidationResult {
  valid: boolean;
  reasons: string[];
  suspectMove: boolean;
  movePct: number | null;
  normalized?: Candle & { timeframe: StoredTimeframe };
}

const FIFTEEN_MIN_MS = 15 * 60 * 1000;
const ONE_DAY_MIN_MS = 23 * 60 * 60 * 1000; // Accounts for 23-hour NY spring-forward trading day
const SUSPECT_MOVE_THRESHOLD = 0.03; // 3%

/**
 * Pure, deterministic candle validation enforcing AURUM data honesty invariants.
 * Never fabricates or interpolates fields; rejects invalid bars with explicit reasons
 * and flags >3% single-bar jumps as SUSPECT_MOVE without rejecting.
 */
export function validateCandle(
  c: CandleValidationInput,
  now: Date = new Date(),
  previousClose?: number | null
): CandleValidationResult {
  const reasons: string[] = [];

  if (c.symbol !== SYMBOL) {
    reasons.push(`Invalid symbol "${c.symbol}"; expected "${SYMBOL}".`);
  }

  if (c.timeframe !== "15min" && c.timeframe !== "1d") {
    reasons.push(
      `Unsupported stored timeframe "${c.timeframe}"; expected "15min" or "1d".`
    );
  }

  const parsedDate = new Date(c.timestamp);
  const validTimestamp =
    typeof c.timestamp === "string" &&
    c.timestamp.endsWith("Z") &&
    !Number.isNaN(parsedDate.getTime());

  if (!validTimestamp) {
    reasons.push(
      `Invalid UTC ISO-8601 timestamp "${c.timestamp}" (must end in "Z").`
    );
  } else {
    const sec = parsedDate.getUTCSeconds();
    const ms = parsedDate.getUTCMilliseconds();
    const min = parsedDate.getUTCMinutes();

    if (sec !== 0 || ms !== 0) {
      reasons.push(
        `Timestamp "${c.timestamp}" must align to exact 00 seconds.`
      );
    } else if (c.timeframe === "15min" && min % 15 !== 0) {
      reasons.push(
        `15min timestamp "${c.timestamp}" must align to :00/:15/:30/:45 UTC.`
      );
    } else if (c.timeframe === "1d" && min !== 0) {
      reasons.push(`1d timestamp "${c.timestamp}" must align to :00 minute UTC.`);
    }

    // Completed candle check: explicit flag + candle close time <= now
    if (!c.is_complete) {
      reasons.push("Candle is not complete (is_complete=false).");
    } else {
      const durationMs =
        c.timeframe === "15min" ? FIFTEEN_MIN_MS : ONE_DAY_MIN_MS;
      const closeTimeMs = parsedDate.getTime() + durationMs;
      if (closeTimeMs > now.getTime()) {
        reasons.push(
          `Candle close time (${new Date(closeTimeMs).toISOString()}) is in the future relative to ${now.toISOString()}.`
        );
      }
    }
  }

  // Price finiteness & positivity
  const prices = [c.open, c.high, c.low, c.close];
  if (prices.some((p) => typeof p !== "number" || !Number.isFinite(p) || p <= 0)) {
    reasons.push("OHLC values must be finite positive numbers.");
  } else {
    if (c.high < Math.max(c.open, c.close)) {
      reasons.push(
        `high (${c.high}) must be >= max(open=${c.open}, close=${c.close}).`
      );
    }
    if (c.low > Math.min(c.open, c.close)) {
      reasons.push(
        `low (${c.low}) must be <= min(open=${c.open}, close=${c.close}).`
      );
    }
    if (c.high < c.low) {
      reasons.push(`high (${c.high}) must be >= low (${c.low}).`);
    }
  }

  if (
    c.spread_close !== null &&
    (typeof c.spread_close !== "number" ||
      !Number.isFinite(c.spread_close) ||
      c.spread_close < 0)
  ) {
    reasons.push("spread_close must be null or a finite number >= 0.");
  }

  if (
    c.volume !== null &&
    (typeof c.volume !== "number" || !Number.isFinite(c.volume) || c.volume < 0)
  ) {
    reasons.push("volume must be null or a finite number >= 0.");
  }

  if (reasons.length > 0) {
    return {
      valid: false,
      reasons,
      suspectMove: false,
      movePct: null,
    };
  }

  // Flag >3% single-bar jumps as SUSPECT_MOVE without rejecting
  const intraBarMove =
    c.open > 0 ? Math.abs(c.close - c.open) / c.open : 0;
  const rangeMove = c.open > 0 ? (c.high - c.low) / c.open : 0;
  const prevCloseMove =
    previousClose && previousClose > 0
      ? Math.abs(c.close - previousClose) / previousClose
      : 0;
  const maxMove = Math.max(intraBarMove, rangeMove, prevCloseMove);
  const suspectMove = maxMove > SUSPECT_MOVE_THRESHOLD;

  return {
    valid: true,
    reasons: [],
    suspectMove,
    movePct: Math.round(maxMove * 10_000) / 100, // percentage with 2 decimals
    normalized: {
      symbol: SYMBOL,
      timeframe: c.timeframe as StoredTimeframe,
      timestamp: parsedDate.toISOString(),
      open: c.open,
      high: c.high,
      low: c.low,
      close: c.close,
      spread_close: c.spread_close,
      volume: c.volume,
      volume_type: c.volume_type,
      data_source: c.data_source,
      is_complete: true,
    },
  };
}
