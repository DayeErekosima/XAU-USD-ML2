import { describe, expect, it, vi } from "vitest";
import { OandaDemoTrader } from "./oandaDemoTrader.ts";

function makeTrader() {
  const cfg: any = {
    OANDA_ENV: "practice",
    OANDA_API_TOKEN: "test-token",
    OANDA_ACCOUNT_ID: "101-004-test",
    ASSUMED_SPREAD_USD: 0.35,
  };
  const logger: any = {
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
    debug: vi.fn(),
    redact: (s: string) => s,
  };
  return new OandaDemoTrader(cfg, null, logger);
}

describe("OandaDemoTrader concurrency races (#4 & #5)", () => {
  it("Race #4: pauseAutoTrade landing during armAutoTrade's pricing await must NOT be overridden", async () => {
    const trader = makeTrader();
    // Start paused at known version
    const p0 = trader.pauseAutoTrade();
    const versionBeforeArm = p0.config_version;

    // Hold the /pricing fetch open with a deferred promise
    let resolvePricing!: (v: any) => void;
    const pricingPromise = new Promise((r) => {
      resolvePricing = r;
    });
    vi.spyOn(trader as any, "oandaFetch").mockImplementation((path: unknown) => {
      if (String(path).startsWith("/pricing")) return pricingPromise;
      return Promise.resolve({});
    });

    // 1. Tab A calls armAutoTrade(versionBeforeArm) — enters await /pricing
    const armPromise = trader.armAutoTrade(versionBeforeArm);

    // 2. While /pricing is in flight, Tab B (or user) calls pauseAutoTrade()
    trader.pauseAutoTrade();

    // 3. Now /pricing resolves
    resolvePricing({ prices: [{ instrument: "XAU_USD" }] });
    const armRes = await armPromise;

    // Arm MUST reject with 409 and MUST leave auto-trade paused!
    expect(armRes.ok).toBe(false);
    expect(armRes.status).toBe(409);
    expect(armRes.enabled).toBe(false);
  });

  it("Race #5: closeOpenGoldPosition landing while executeSignal is in flight must block /orders submission", async () => {
    const trader = makeTrader();
    let orderPosted = false;

    // Hold /openTrades open during executeSignal so closeOpenGoldPosition can land mid-flight
    let resolveOpenTrades!: (v: any) => void;
    let openTradesCalls = 0;
    const firstOpenTrades = new Promise((r) => {
      resolveOpenTrades = r;
    });

    vi.spyOn(trader, "getAccountSnapshot").mockResolvedValue({
      accountId: "101-004-test",
      currency: "USD",
      balance: 10000,
      nav: 10000,
      unrealizedPl: 0,
      marginAvailable: 10000,
      openPosition: null,
    });
    vi.spyOn(trader as any, "getUsdPerAccountCurrency").mockResolvedValue(1.0);
    vi.spyOn(trader as any, "oandaFetch").mockImplementation((path: unknown, init?: unknown) => {
      const p = String(path);
      const reqInit = init as RequestInit | undefined;
      if (p === "/openTrades") {
        openTradesCalls += 1;
        if (openTradesCalls === 1) return firstOpenTrades;
        return Promise.resolve({ trades: [] });
      }
      if (p === "/pendingOrders") return Promise.resolve({ orders: [] });
      if (p === "/orders" && reqInit?.method === "POST") {
        orderPosted = true;
        return Promise.resolve({
          orderFillTransaction: { id: "999", price: "3600.00", tradeOpened: { tradeID: "999" } },
        });
      }
      return Promise.resolve({});
    });

    // 1. Scan/executeSignal starts while armed and pauses awaiting /openTrades
    const execPromise = trader.executeSignal({
      id: `race-test-${Date.now()}`,
      system: "GOLD_SELL_4SIG",
      instrument: "XAU_USD",
      decision: "SELL",
      order_type: "MARKET",
      trade_setup: {
        direction: "SELL",
        entry_price: 3600,
        stop_loss: 3621.6,
        take_profit_1: 3546,
      },
    });

    // Yield microtasks so executeSignal reaches /openTrades await
    await new Promise((r) => setTimeout(r, 10));

    // 2. User hits Emergency Close (which pauses auto-trade and closes everything)
    await trader.closeOpenGoldPosition();

    // 3. Now executeSignal's /openTrades resolves
    resolveOpenTrades({ trades: [] });
    const execRes = await execPromise;

    // executeSignal MUST abort before POST /orders!
    expect(orderPosted).toBe(false);
    expect(execRes.executed).toBe(false);
  });
});
