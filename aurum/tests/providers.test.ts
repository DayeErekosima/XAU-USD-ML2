import { describe, expect, it, vi } from "vitest";
import { loadConfig } from "../server/config/env.ts";
import { createLogger } from "../server/config/logger.ts";
import { CreditBudgetManager } from "../server/market_data/budget.ts";
import {
  CIRCUIT_FAILURE_THRESHOLD,
  CIRCUIT_OPEN_DURATION_MS,
  MarketDataManager,
} from "../server/market_data/manager.ts";
import {
  normalizeOandaCandlesResponse,
  normalizeOandaPricingResponse,
  OandaProvider,
} from "../server/market_data/oanda.ts";
import {
  ProviderRequestError,
  type MarketDataProvider,
} from "../server/market_data/provider.ts";
import {
  normalizeTwelveDataPriceResponse,
  normalizeTwelveDataSeriesResponse,
} from "../server/market_data/twelvedata.ts";
import {
  OANDA_M15_CANDLES_FIXTURE,
  OANDA_PRICING_FIXTURE,
} from "./fixtures/oanda.fixture.ts";
import {
  TWELVE_DATA_HTTP200_ERROR_FIXTURE,
  TWELVE_DATA_M15_SERIES_FIXTURE,
  TWELVE_DATA_PRICE_FIXTURE,
} from "./fixtures/twelvedata.fixture.ts";

describe("OANDA & Twelve Data providers, credit budget, and circuit-breaker failover", () => {
  it("normalizes OANDA price=MBA candles separating complete vs forming with real spread_close & tick volume", () => {
    const res = normalizeOandaCandlesResponse(
      OANDA_M15_CANDLES_FIXTURE,
      "15min"
    );
    expect(res.completed).toHaveLength(2);
    expect(res.forming).not.toBeNull();
    expect(res.completed[0]?.symbol).toBe("XAU/USD");
    expect(res.completed[0]?.spread_close).toBeCloseTo(0.3, 5);
    expect(res.completed[0]?.volume).toBe(1420);
    expect(res.completed[0]?.volume_type).toBe("tick");
    expect(res.forming?.is_complete).toBe(false);
    expect(res.forming?.timestamp).toBe("2025-01-06T12:30:00.000Z");

    const quote = normalizeOandaPricingResponse(OANDA_PRICING_FIXTURE);
    expect(quote.symbol).toBe("XAU/USD");
    expect(quote.bid).toBe(2645.62);
    expect(quote.ask).toBe(2645.92);
    expect(quote.price).toBe(2645.77);
    expect(quote.spread).toBeCloseTo(0.3, 5);
    expect(quote.spread_is_assumed).toBe(false);
    expect(quote.bid_ask_available).toBe(true);
  });

  it("omits OANDA `count` param when both `from` and `to` are supplied", async () => {
    const { config } = loadConfig({
      OANDA_API_TOKEN: "tok-secret-test",
      OANDA_ACCOUNT_ID: "101-001-999",
    });
    const logger = createLogger(config, {
      info: () => undefined,
      warn: () => undefined,
      error: () => undefined,
    });
    const budget = new CreditBudgetManager(config, null);

    let capturedUrl = "";
    const fakeFetch: typeof fetch = async (input) => {
      capturedUrl = String(input);
      return new Response(JSON.stringify(OANDA_M15_CANDLES_FIXTURE), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    };

    const oanda = new OandaProvider(config, budget, logger, fakeFetch);
    await oanda.fetchCandles({
      timeframe: "15min",
      from: new Date("2025-01-06T12:00:00.000Z"),
      to: new Date("2025-01-06T13:00:00.000Z"),
      count: 500,
    });

    const parsed = new URL(capturedUrl);
    expect(parsed.searchParams.get("from")).toBe("2025-01-06T12:00:00.000Z");
    expect(parsed.searchParams.get("to")).toBe("2025-01-06T13:00:00.000Z");
    expect(parsed.searchParams.has("count")).toBe(false);
    expect(parsed.searchParams.get("price")).toBe("MBA");
  });

  it("normalizes Twelve Data series & price with ASSUMED_SPREAD_USD and detects HTTP-200 JSON error body", () => {
    const now = new Date("2025-01-06T12:35:00.000Z");
    const res = normalizeTwelveDataSeriesResponse(
      TWELVE_DATA_M15_SERIES_FIXTURE,
      "15min",
      now
    );
    expect(res.completed).toHaveLength(2);
    expect(res.forming?.timestamp).toBe("2025-01-06T12:30:00.000Z");
    expect(res.completed[0]?.volume).toBeNull();
    expect(res.completed[0]?.volume_type).toBe("none");
    expect(res.completed[0]?.spread_close).toBeNull();

    const quote = normalizeTwelveDataPriceResponse(
      TWELVE_DATA_PRICE_FIXTURE,
      0.35,
      now
    );
    expect(quote.bid).toBeNull();
    expect(quote.ask).toBeNull();
    expect(quote.spread).toBe(0.35);
    expect(quote.spread_is_assumed).toBe(true);
    expect(quote.bid_ask_available).toBe(false);

    expect(() =>
      normalizeTwelveDataSeriesResponse(
        TWELVE_DATA_HTTP200_ERROR_FIXTURE,
        "15min",
        now
      )
    ).toThrow(ProviderRequestError);
  });

  it("enforces Twelve Data credit priorities and >30% daily reserve for BACKFILL", async () => {
    const { config } = loadConfig({
      TWELVE_DATA_PLAN: "free",
      TWELVE_DATA_CREDITS_PER_MIN: "8",
      TWELVE_DATA_CREDITS_PER_DAY: "10",
    });
    const budget = new CreditBudgetManager(config, null);
    const baseTime = new Date("2025-01-06T12:00:00.000Z");

    // Spend 7 of 10 daily credits -> 30% remaining (backfill requires strictly >30%)
    for (let i = 0; i < 7; i++) {
      await budget.recordUsage("twelvedata", 1, 1, new Date(baseTime.getTime() - 120_000));
    }
    const bfDecision = await budget.canSpend("twelvedata", 1, "BACKFILL", baseTime);
    expect(bfDecision.allowed).toBe(false);

    // Higher-priority CANDLE_CLOSE still allowed
    const closeDecision = await budget.canSpend("twelvedata", 1, "CANDLE_CLOSE", baseTime);
    expect(closeDecision.allowed).toBe(true);
  });

  it("opens circuit breaker after 5 consecutive primary failures, fails over, and logs PROVIDER_FAILOVER", async () => {
    let clockMs = Date.parse("2025-01-06T12:00:00.000Z");
    const { config } = loadConfig({
      MARKET_DATA_PROVIDER: "oanda",
      MARKET_DATA_FALLBACK_PROVIDER: "twelvedata",
    });
    const logger = createLogger(config, {
      info: () => undefined,
      warn: () => undefined,
      error: () => undefined,
    });

    const failingPrimary: MarketDataProvider = {
      name: "oanda",
      isConfigured: () => true,
      fetchCandles: async () => {
        throw new Error("OANDA upstream timeout");
      },
      fetchLiveQuote: async () => {
        throw new Error("OANDA upstream timeout");
      },
    };

    const healthyFallback: MarketDataProvider = {
      name: "twelvedata",
      isConfigured: () => true,
      fetchCandles: async () =>
        normalizeTwelveDataSeriesResponse(
          TWELVE_DATA_M15_SERIES_FIXTURE,
          "15min",
          new Date(clockMs)
        ),
      fetchLiveQuote: async () =>
        normalizeTwelveDataPriceResponse(
          TWELVE_DATA_PRICE_FIXTURE,
          0.3,
          new Date(clockMs)
        ),
    };

    const onFailover = vi.fn();
    const manager = new MarketDataManager(
      config,
      { oanda: failingPrimary, twelvedata: healthyFallback },
      logger,
      { onProviderFailover: onFailover },
      () => clockMs
    );

    // First 4 failures reject directly without opening circuit yet
    for (let i = 0; i < CIRCUIT_FAILURE_THRESHOLD - 1; i++) {
      await expect(manager.fetchLiveQuote()).rejects.toThrow("OANDA upstream timeout");
      expect(manager.getState().circuit_state).toBe("CLOSED");
    }

    // 5th failure opens circuit and immediately fails over to Twelve Data
    const quote = await manager.fetchLiveQuote();
    expect(quote.provider).toBe("twelvedata");
    expect(quote.spread_is_assumed).toBe(true);
    expect(manager.getState().circuit_state).toBe("OPEN");
    expect(manager.getState().fallback_active).toBe(true);
    expect(onFailover).toHaveBeenCalledOnce();

    // After 5-minute cooldown expires, circuit closes again
    clockMs += CIRCUIT_OPEN_DURATION_MS + 1000;
    expect(manager.getState().circuit_state).toBe("CLOSED");
  });
});
