import { describe, expect, it } from "vitest";
import {
  calculatePracticePositionUnits,
  MAX_HOLD_MINUTES_PARITY,
} from "../server/execution/oandaDemoTrader.ts";

describe("Phase 1 — OANDA Practice Position Sizing (Step 1.2) & Exit Parity (Step 1.5)", () => {
  it("converts GBP risk budget to USD correctly and keeps loss <= configured risk %", () => {
    // £100,000 GBP @ 3% risk = £3,000 GBP = $3,810 USD at GBP/USD = 1.27
    // Risk per oz = $5.00 SL + $0.50 cost = $5.50 USD -> floor(3810 / 5.50) = 692 oz
    const res = calculatePracticePositionUnits({
      accountNav: 100_000,
      accountCurrency: "GBP",
      usdPerAccountCurrency: 1.27,
      riskPct: 3.0,
      slDistanceUsd: 5.0,
      estimatedCostUsdPerOz: 0.5,
    });
    expect(res.ok).toBe(true);
    expect(res.units).toBe(692);
    expect(res.estimatedLossAccountCcy).toBeLessThanOrEqual(3000.0);
    expect(res.estimatedLossAccountCcy).toBeGreaterThan(2990.0);
  });

  it("prevents oversizing on weaker home currencies like CAD (fails under previous naive bug)", () => {
    // CA$10,000 @ 3% = CA$300. At 1 CAD = 0.7143 USD, budget = $214.29 USD.
    // Risk per oz = $5.50 -> floor(214.29 / 5.50) = 38 oz (naive bug would size 60 oz = CA$462 = 4.62%!)
    const res = calculatePracticePositionUnits({
      accountNav: 10_000,
      accountCurrency: "CAD",
      usdPerAccountCurrency: 1 / 1.4,
      riskPct: 3.0,
      slDistanceUsd: 5.0,
      estimatedCostUsdPerOz: 0.5,
    });
    expect(res.ok).toBe(true);
    expect(res.units).toBe(38);
    expect(res.estimatedLossAccountCcy).toBeLessThanOrEqual(300.0);
  });

  it("handles USD accounts with fx = 1.0 cleanly", () => {
    const res = calculatePracticePositionUnits({
      accountNav: 10_000,
      accountCurrency: "USD",
      usdPerAccountCurrency: null,
      riskPct: 1.0,
      slDistanceUsd: 4.5,
      estimatedCostUsdPerOz: 0.5,
    });
    expect(res.ok).toBe(true);
    expect(res.units).toBe(20);
    expect(res.estimatedLossAccountCcy).toBe(100);
  });

  it("refuses to silently oversize when even 1 oz exceeds risk budget (e.g. $100 account)", () => {
    const res = calculatePracticePositionUnits({
      accountNav: 100,
      accountCurrency: "USD",
      usdPerAccountCurrency: 1.0,
      riskPct: 3.0,
      slDistanceUsd: 5.0,
      estimatedCostUsdPerOz: 0.5,
    });
    expect(res.ok).toBe(false);
    expect(res.units).toBe(0);
  });

  it("fails safely when FX rate is missing or stale on a non-USD account", () => {
    const res = calculatePracticePositionUnits({
      accountNav: 50_000,
      accountCurrency: "GBP",
      usdPerAccountCurrency: null,
      riskPct: 2.0,
      slDistanceUsd: 5.0,
      estimatedCostUsdPerOz: 0.5,
    });
    expect(res.ok).toBe(false);
    expect(res.units).toBe(0);
    expect(res.reason).toContain("GBP/USD");
  });

  it("enforces 120-minute time-stop parity matching backtest max_hold_bars_15m = 8", () => {
    expect(MAX_HOLD_MINUTES_PARITY).toBe(120);
  });
});
