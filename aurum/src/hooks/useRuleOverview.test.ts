import { describe, expect, it } from "vitest";
import {
  computeElapsedMs,
  deriveFreshness,
  maxOpenMarketQuoteAgeMs,
  type RuleOverview,
} from "./useRuleOverview.ts";

function makeOverview(overrides: Partial<RuleOverview> = {}): RuleOverview {
  return {
    configured: true,
    is_demo: true,
    enabled: true,
    risk_pct: 5,
    config_version: 1,
    max_open_trades_per_pair: 1,
    health: { account_ok: true, pricing_ok: true, positions_ok: true },
    account: {
      accountId: "101-004-demo",
      currency: "GBP",
      balance: 10000,
      nav: 10000,
      unrealizedPl: 0,
      marginAvailable: 10000,
    },
    money_at_risk_account_ccy: 0,
    money_at_risk_pct: 0,
    prices: {
      XAU_USD: { bid: 3600, ask: 3600.4, spread: 0.4, tradeable: true, tick_age_ms: 2_000 },
      EUR_USD: { bid: 1.07, ask: 1.0701, spreadPips: 1.0, tradeable: true, tick_age_ms: 3_000 },
      GBP_JPY: { bid: 206.1, ask: 206.13, spreadPips: 3.0, tradeable: true, tick_age_ms: 1_500 },
      USD_JPY: { bid: 161.8, ask: 161.82, spreadPips: 2.0, tradeable: true, tick_age_ms: 1_000 },
      NAS100_USD: { bid: 27500, ask: 27502, spread: 2.0, tradeable: true, tick_age_ms: 2_500 },
    },
    open_trades: [],
    pending_limits: [],
    recent_executions: [],
    ...overrides,
  };
}

describe("deriveFreshness", () => {
  it("1. first load fails -> DISCONNECTED (and initial mount with 0 failures -> LOADING)", () => {
    expect(
      deriveFreshness({
        data: null,
        lastPerfMs: null,
        lastWallMs: null,
        nowPerfMs: 1_000,
        nowWallMs: 1_700_000_000_000,
        consecutiveFailures: 0,
      })
    ).toBe("LOADING");

    expect(
      deriveFreshness({
        data: null,
        lastPerfMs: null,
        lastWallMs: null,
        nowPerfMs: 5_000,
        nowWallMs: 1_700_000_004_000,
        consecutiveFailures: 1,
      })
    ).toBe("DISCONNECTED");
  });

  it("2. one missed poll at 12s -> still LIVE; second missed poll at 20s -> STALE", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;
    const data = makeOverview();

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 12_000,
        nowWallMs: baseWall + 12_000,
        consecutiveFailures: 1,
      })
    ).toBe("LIVE");

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 20_000,
        nowWallMs: baseWall + 20_000,
        consecutiveFailures: 2,
      })
    ).toBe("STALE");
  });

  it("3. server responds freshly (2s ago) but ALL tradeable quotes are frozen (>=60s) -> STALE", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;
    const data = makeOverview({
      prices: {
        XAU_USD: { bid: 3600, ask: 3600.4, spread: 0.4, tradeable: true, tick_age_ms: 65_000 },
        EUR_USD: { bid: 1.07, ask: 1.0701, spreadPips: 1.0, tradeable: true, tick_age_ms: 70_000 },
      },
    });

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 2_000,
        nowWallMs: baseWall + 2_000,
        consecutiveFailures: 0,
      })
    ).toBe("STALE");
  });

  it("8. fail-closed on missing data: empty prices {}, all-null quotes, or missing health -> STALE", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;

    // prices: {}
    expect(
      deriveFreshness({
        data: makeOverview({ prices: {} }),
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 2_000,
        nowWallMs: baseWall + 2_000,
        consecutiveFailures: 0,
      })
    ).toBe("STALE");

    // every quote null
    expect(
      deriveFreshness({
        data: makeOverview({ prices: { XAU_USD: null, EUR_USD: null } }),
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 2_000,
        nowWallMs: baseWall + 2_000,
        consecutiveFailures: 0,
      })
    ).toBe("STALE");

    // health missing
    expect(
      deriveFreshness({
        data: makeOverview({ health: undefined as any }),
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 2_000,
        nowWallMs: baseWall + 2_000,
        consecutiveFailures: 0,
      })
    ).toBe("STALE");
  });

  it("9. one quiet market (16s old tick, 9s after good poll) does NOT dim the whole screen -> LIVE", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;
    const data = makeOverview({
      prices: {
        XAU_USD: { bid: 3600, ask: 3600.4, spread: 0.4, tradeable: true, tick_age_ms: 16_000 },
        EUR_USD: { bid: 1.07, ask: 1.0701, spreadPips: 1.0, tradeable: true, tick_age_ms: 2_000 },
      },
    });

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 9_000,
        nowWallMs: baseWall + 9_000,
        consecutiveFailures: 0,
      })
    ).toBe("LIVE");
  });

  it("4. one market closed (48h old tick), rest live -> LIVE (market closure is NOT stale)", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;
    const data = makeOverview({
      prices: {
        XAU_USD: { bid: 3600, ask: 3600.4, spread: 0.4, tradeable: false, tick_age_ms: 172_800_000 },
        EUR_USD: { bid: 1.07, ask: 1.0701, spreadPips: 1.0, tradeable: true, tick_age_ms: 2_000 },
        USD_JPY: { bid: 161.8, ask: 161.82, spreadPips: 2.0, tradeable: true, tick_age_ms: 1_500 },
      },
    });

    expect(maxOpenMarketQuoteAgeMs(data.prices)).toBe(2_000);
    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 4_000,
        nowWallMs: baseWall + 4_000,
        consecutiveFailures: 0,
      })
    ).toBe("LIVE");
  });

  it("5. partial broker failure (pricing ok, positions_ok false) -> STALE", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;
    const data = makeOverview({
      health: { account_ok: true, pricing_ok: true, positions_ok: false },
      open_trades: null,
    });

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 2_000,
        nowWallMs: baseWall + 2_000,
        consecutiveFailures: 0,
      })
    ).toBe("STALE");
  });

  it("6. monotonic clock handles both NTP backwards jump and laptop sleep", () => {
    expect(computeElapsedMs(10_000, 1_700_000_090_000, 40_000, 1_700_000_000_000)).toBe(30_000);

    const data = makeOverview();
    expect(
      deriveFreshness({
        data,
        lastPerfMs: 10_000,
        lastWallMs: 1_700_000_000_000,
        nowPerfMs: 12_000,
        nowWallMs: 1_700_007_200_000,
        consecutiveFailures: 0,
      })
    ).toBe("DISCONNECTED");
  });

  it("7. every market closed (weekend/Christmas) -> LIVE while polls succeed, STALE if polling stops", () => {
    const basePerf = 10_000;
    const baseWall = 1_700_000_000_000;
    const data = makeOverview({
      prices: {
        XAU_USD: { bid: 3600, ask: 3600.4, spread: 0.4, tradeable: false, tick_age_ms: 172_800_000 },
        EUR_USD: { bid: 1.07, ask: 1.0701, spreadPips: 1.0, tradeable: false, tick_age_ms: 172_800_000 },
        GBP_JPY: { bid: 206.1, ask: 206.13, spreadPips: 3.0, tradeable: false, tick_age_ms: 172_800_000 },
        USD_JPY: { bid: 161.8, ask: 161.82, spreadPips: 2.0, tradeable: false, tick_age_ms: 172_800_000 },
        NAS100_USD: { bid: 27500, ask: 27502, spread: 2.0, tradeable: false, tick_age_ms: 172_800_000 },
      },
    });

    expect(maxOpenMarketQuoteAgeMs(data.prices)).toBeNull();

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 5_000,
        nowWallMs: baseWall + 5_000,
        consecutiveFailures: 0,
      })
    ).toBe("LIVE");

    expect(
      deriveFreshness({
        data,
        lastPerfMs: basePerf,
        lastWallMs: baseWall,
        nowPerfMs: basePerf + 30_000,
        nowWallMs: baseWall + 30_000,
        consecutiveFailures: 0,
      })
    ).toBe("STALE");
  });
});
