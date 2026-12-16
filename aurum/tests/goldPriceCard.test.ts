import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { MarketPricePayload } from "../shared/contracts.ts";
import { GoldPriceCard } from "../src/components/GoldPriceCard.tsx";

describe("GoldPriceCard live vs fallback vs unconfigured rendering", () => {
  it("renders live OANDA mid price, real bid/ask, forming OHLC, and Tick Volume badge without ASSUMED", () => {
    const livePayload: MarketPricePayload = {
      price: 2652.35,
      bid: 2652.2,
      ask: 2652.5,
      spread: 0.3,
      bid_ask_available: true,
      spread_is_assumed: false,
      forming_candle: {
        timestamp: "2026-12-15T14:15:00.000Z",
        open: 2650.1,
        high: 2653.4,
        low: 2649.8,
        close: 2652.35,
        volume: 842,
        is_complete: false,
      },
      previous_close: 2640.0,
      daily_change_abs: 12.35,
      daily_change_pct: 0.47,
      sessions: {
        active_sessions: ["LONDON", "NEW_YORK"],
        overlap: "LONDON_NEW_YORK",
        trading_day_open: "2026-12-14T22:00:00.000Z",
      },
      provider: "oanda",
      provider_timestamp: "2026-12-15T14:20:05.000Z",
      fetched_at: "2026-12-15T14:20:06.000Z",
      age_seconds: 1,
      volume: 842,
      volume_type: "tick",
    };

    const html = renderToStaticMarkup(
      createElement(GoldPriceCard, {
        price: livePayload,
        dataStatus: "LIVE",
      })
    );

    expect(html).toContain("2652.35");
    expect(html).toContain("2652.20 / 2652.50");
    expect(html).toContain("$0.30");
    expect(html).toContain("Tick Volume");
    expect(html).toContain("LIVE");
    expect(html).not.toContain("ASSUMED");
  });

  it("renders Twelve Data fallback with explicit ASSUMED spread badge and Bid/Ask N/A", () => {
    const fallbackPayload: MarketPricePayload = {
      price: 2648.9,
      bid: null,
      ask: null,
      spread: 0.3,
      bid_ask_available: false,
      spread_is_assumed: true,
      forming_candle: {
        timestamp: "2026-12-15T14:15:00.000Z",
        open: 2647.5,
        high: 2649.2,
        low: 2647.1,
        close: 2648.9,
        volume: null,
        is_complete: false,
      },
      previous_close: 2655.0,
      daily_change_abs: -6.1,
      daily_change_pct: -0.23,
      sessions: {
        active_sessions: ["NEW_YORK"],
        overlap: null,
        trading_day_open: "2026-12-14T22:00:00.000Z",
      },
      provider: "twelvedata",
      provider_timestamp: "2026-12-15T14:20:00.000Z",
      fetched_at: "2026-12-15T14:20:10.000Z",
      age_seconds: 10,
      volume: null,
      volume_type: "none",
    };

    const html = renderToStaticMarkup(
      createElement(GoldPriceCard, {
        price: fallbackPayload,
        dataStatus: "DELAYED",
      })
    );

    expect(html).toContain("2648.90");
    expect(html).toContain("Bid/Ask N/A");
    expect(html).toContain("ASSUMED");
    expect(html).toContain("Volume N/A");
    expect(html).not.toContain("Tick Volume");
  });

  it("renders honest NOT_CONFIGURED state with zero simulated prices", () => {
    const html = renderToStaticMarkup(
      createElement(GoldPriceCard, {
        price: null,
        dataStatus: "NOT_CONFIGURED",
      })
    );

    expect(html).toContain("NOT_CONFIGURED");
    expect(html).toContain("No simulated quotes are displayed");
  });
});
