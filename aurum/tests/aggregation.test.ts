import { describe, expect, it } from "vitest";
import { SYMBOL } from "../shared/constants.ts";
import type { Candle } from "../shared/contracts.ts";
import {
  aggregate15mTo1dFallback,
  aggregate15mToHtf,
} from "../server/market_data/aggregation.ts";

function makeBar(
  timestamp: string,
  o: number,
  h: number,
  l: number,
  c: number,
  vol: number | null = 100
): Candle {
  return {
    symbol: SYMBOL,
    timeframe: "15min",
    timestamp,
    open: o,
    high: h,
    low: l,
    close: c,
    spread_close: 0.25,
    volume: vol,
    volume_type: vol !== null ? "tick" : "none",
    data_source: "oanda",
    is_complete: true,
  };
}

describe("server/market_data/aggregation — deterministic 1h, 4h, and 1d fallback", () => {
  it("aggregates 4x15min into completed 1h candle and excludes still-forming buckets", () => {
    const bars: Candle[] = [
      makeBar("2025-01-06T08:00:00.000Z", 2640, 2643, 2639, 2642, 100),
      makeBar("2025-01-06T08:15:00.000Z", 2642, 2647, 2641, 2645, 110),
      makeBar("2025-01-06T08:30:00.000Z", 2645, 2646, 2637, 2639, 140),
      makeBar("2025-01-06T08:45:00.000Z", 2639, 2644, 2638, 2643.5, 150),
      // Bucket 09:00 still forming when now = 09:30Z
      makeBar("2025-01-06T09:00:00.000Z", 2643.5, 2645, 2642, 2644, 90),
    ];

    const h1 = aggregate15mToHtf(
      bars,
      "1h",
      new Date("2025-01-06T09:30:00.000Z")
    );
    expect(h1).toHaveLength(1);
    expect(h1[0]).toMatchObject({
      timeframe: "1h",
      timestamp: "2025-01-06T08:00:00.000Z",
      open: 2640,
      high: 2647,
      low: 2637,
      close: 2643.5,
      volume: 500,
      constituents: 4,
      partial: false,
    });
  });

  it("aligns 4h buckets to 00/04/08/12/16/20 UTC and flags partial buckets accurately", () => {
    const bars: Candle[] = [
      makeBar("2025-01-06T04:00:00.000Z", 2630, 2635, 2628, 2634, 200),
      makeBar("2025-01-06T07:45:00.000Z", 2634, 2640, 2633, 2639, 300),
    ];

    const h4 = aggregate15mToHtf(
      bars,
      "4h",
      new Date("2025-01-06T08:00:00.000Z")
    );
    expect(h4).toHaveLength(1);
    expect(h4[0]).toMatchObject({
      timeframe: "4h",
      timestamp: "2025-01-06T04:00:00.000Z",
      open: 2630,
      high: 2640,
      low: 2628,
      close: 2639,
      volume: 500,
      constituents: 2,
      partial: true,
    });
  });

  it("aggregates 1d fallback from 15min bars on 17:00 NY boundaries only when not already stored", () => {
    // Monday 2025-01-06 17:00 NY = 2025-01-06T22:00:00.000Z (EST)
    const bars: Candle[] = [
      makeBar("2025-01-06T23:00:00.000Z", 2640, 2645, 2638, 2642, 100),
      makeBar("2025-01-07T15:00:00.000Z", 2642, 2655, 2641, 2651, 250),
    ];

    const fallback = aggregate15mTo1dFallback(
      bars,
      new Set(),
      new Date("2025-01-08T00:00:00.000Z")
    );
    expect(fallback).toHaveLength(1);
    expect(fallback[0]?.timestamp).toBe("2025-01-06T22:00:00.000Z");
    expect(fallback[0]?.open).toBe(2640);
    expect(fallback[0]?.high).toBe(2655);
    expect(fallback[0]?.close).toBe(2651);

    // Skips if already stored in timeframe='1d'
    const skipped = aggregate15mTo1dFallback(
      bars,
      new Set(["2025-01-06T22:00:00.000Z"]),
      new Date("2025-01-08T00:00:00.000Z")
    );
    expect(skipped).toHaveLength(0);
  });
});
