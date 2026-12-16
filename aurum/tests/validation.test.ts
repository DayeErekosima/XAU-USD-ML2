import { describe, expect, it } from "vitest";
import { validateCandle } from "../server/data_validation/index.ts";

const NOW = new Date("2025-01-06T14:00:00.000Z");

function makeValidCandle() {
  return {
    symbol: "XAU/USD",
    timeframe: "15min",
    timestamp: "2025-01-06T12:00:00.000Z",
    open: 2640.5,
    high: 2644.8,
    low: 2639.2,
    close: 2643.1,
    spread_close: 0.3,
    volume: 1420,
    volume_type: "tick" as const,
    data_source: "oanda" as const,
    is_complete: true,
  };
}

describe("server/data_validation — validateCandle", () => {
  it("accepts a valid completed 15min candle", () => {
    const res = validateCandle(makeValidCandle(), NOW, 2640.0);
    expect(res.valid).toBe(true);
    expect(res.suspectMove).toBe(false);
    expect(res.normalized?.symbol).toBe("XAU/USD");
  });

  it("rejects non-XAU/USD symbols, invalid OHLC bounds, and unaligned timestamps", () => {
    const badSymbol = validateCandle(
      { ...makeValidCandle(), symbol: "XAU_USD" },
      NOW
    );
    expect(badSymbol.valid).toBe(false);

    const badHigh = validateCandle(
      { ...makeValidCandle(), high: 2641.0, close: 2643.1 },
      NOW
    );
    expect(badHigh.valid).toBe(false);

    const badLow = validateCandle(
      { ...makeValidCandle(), low: 2641.0, open: 2640.5 },
      NOW
    );
    expect(badLow.valid).toBe(false);

    const unaligned = validateCandle(
      { ...makeValidCandle(), timestamp: "2025-01-06T12:07:00.000Z" },
      NOW
    );
    expect(unaligned.valid).toBe(false);
  });

  it("rejects incomplete candles and candles whose close time is in the future", () => {
    const incomplete = validateCandle(
      { ...makeValidCandle(), is_complete: false },
      NOW
    );
    expect(incomplete.valid).toBe(false);

    const futureBar = validateCandle(
      { ...makeValidCandle(), timestamp: "2025-01-06T13:45:00.000Z" },
      new Date("2025-01-06T13:55:00.000Z")
    );
    expect(futureBar.valid).toBe(false);
  });

  it("flags >3% single-bar jumps as SUSPECT_MOVE without rejecting the candle", () => {
    const bigMove = validateCandle(
      {
        ...makeValidCandle(),
        open: 2600,
        high: 2710,
        low: 2595,
        close: 2705,
      },
      NOW,
      2600
    );
    expect(bigMove.valid).toBe(true);
    expect(bigMove.suspectMove).toBe(true);
    expect(bigMove.movePct).toBeGreaterThan(3);
  });
});
