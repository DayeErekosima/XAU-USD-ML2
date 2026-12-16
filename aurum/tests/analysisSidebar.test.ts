import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  AnalysisSidebar,
  computeReasoningFactors,
} from "../src/components/AnalysisSidebar.tsx";
import type {
  IndicatorsLatestPayload,
  MacroContextPayload,
  MtfAnalysisPayload,
  StructurePayload,
} from "../shared/contracts.ts";

describe("AnalysisSidebar — honest Model Not Trained state & deterministic reasoning bars", () => {
  it("renders honest Model Not Trained state with zero fake target prices or confidence percentages", () => {
    const html = renderToStaticMarkup(
      createElement(AnalysisSidebar, {
        horizon: "15min",
        onChangeHorizon: () => undefined,
        forecastOverlay: null,
        mlStatus: "NOT_CONFIGURED",
        snapshot: null,
        indicatorsLatest: null,
        mtf: null,
        structure: null,
        macro: null,
        eventRisk: null,
        contextStatus: {
          finnhub: {
            configured: false,
            status: "NOT_CONFIGURED",
            last_fetch_at: null,
            error: "FINNHUB_API_KEY is not configured.",
          },
          fred: {
            configured: false,
            status: "NOT_CONFIGURED",
            last_fetch_at: null,
            error: "FRED_API_KEY is not configured.",
          },
        },
        marketOpen: false,
        nextOpenIso: "2026-12-20T22:00:00.000Z",
        clockOffsetMs: 0,
      })
    );

    expect(html).toContain("Model Not Trained");
    expect(html).toContain("Awaiting Step 14 Trained Ensemble");
    expect(html).toContain(
      "composite model agreement index — not probability of profit"
    );
    expect(html).toContain("No Trade");
    expect(html).toContain("RSI —");
    expect(html).toContain("Unavailable");
    // Must not contain any fabricated dollar target prices when forecastOverlay === null
    expect(html).not.toMatch(/\$\d{4}\.\d{2}/);
  });

  it("renders amber Event-Risk Lockout banner when in_risk_window is true", () => {
    const html = renderToStaticMarkup(
      createElement(AnalysisSidebar, {
        horizon: "1h",
        onChangeHorizon: () => undefined,
        forecastOverlay: null,
        mlStatus: "OK",
        snapshot: {
          timeframe: "1h",
          as_of_candle: "2026-12-16T18:00:00.000Z",
          regime: "TRENDING_BULL",
          volatility_regime: "NORMAL",
          trend_bias: "BULLISH",
          indicators: {},
          volume_type: "tick",
          structure_trend: "BULLISH",
          nearest_support: 2640,
          nearest_resistance: 2680,
        },
        indicatorsLatest: {
          timeframe: "1h",
          as_of_candle: "2026-12-16T18:00:00.000Z",
          volume_type: "tick",
          values: {
            rsi_14: 62.4,
            ema_9: 2665,
            ema_21: 2658,
            ema_50: 2649,
            macd_hist: 0.42,
            vwap: 2660,
            close: 2666,
          },
        },
        mtf: null,
        structure: null,
        macro: null,
        eventRisk: {
          in_risk_window: true,
          window_minutes_before: 30,
          window_minutes_after: 30,
          next_high_impact: {
            event: "FOMC Interest Rate Decision",
            country: "US",
            scheduled_at: "2026-12-16T19:00:00.000Z",
            minutes_until: 20,
            impact: "high",
          },
          active_events: [
            {
              id: 1,
              provider: "finnhub",
              provider_event_id: null,
              country: "US",
              event: "FOMC Interest Rate Decision",
              category: "CENTRAL_BANK",
              impact: "high",
              scheduled_at: "2026-12-16T19:00:00.000Z",
              actual: null,
              forecast: 4.25,
              previous: 4.5,
              unit: "%",
              fetched_at: "2026-12-16T18:00:00.000Z",
              updated_at: "2026-12-16T18:00:00.000Z",
            },
          ],
        },
        contextStatus: null,
        marketOpen: true,
        nextOpenIso: null,
        clockOffsetMs: 0,
      })
    );

    expect(html).toContain("Event-Risk Lockout Active");
    expect(html).toContain("FOMC Interest Rate Decision");
    expect(html).toContain("RSI 62.4");
    expect(html).toContain("TRENDING BULL");
  });

  it("computes all 4 reasoning factor bars strictly from real Steps 6-9 payloads", () => {
    const macro: MacroContextPayload = {
      as_of: "2026-12-15T00:00:00.000Z",
      series: [
        {
          series_id: "DFII10",
          label: "10Y TIPS Real Yield",
          subtitle: "US 10-Year Treasury Inflation-Indexed Constant Maturity",
          unit: "%",
          gold_relationship: "INVERSE",
          latest_value: 1.95,
          latest_date: "2026-12-14",
          previous_value: 2.03,
          daily_change: -0.08,
          available_at: "2026-12-15T00:00:00.000Z",
          source: "fred",
          history: [],
        },
        {
          series_id: "DTWEXBGS",
          label: "Nominal Broad USD Index",
          subtitle: "Trade-Weighted Broad USD Index (FRED Daily — not intraday DXY)",
          unit: "idx",
          gold_relationship: "INVERSE",
          latest_value: 124.2,
          latest_date: "2026-12-14",
          previous_value: 124.7,
          daily_change: -0.5,
          available_at: "2026-12-15T00:00:00.000Z",
          source: "fred",
          history: [],
        },
      ],
    };
    const mtf: MtfAnalysisPayload = {
      as_of_candle: "2026-12-15T12:00:00.000Z",
      overall_alignment: "STRONG_BULLISH",
      alignment_score: 0.85,
      daily_bias: "BULLISH",
      countertrend_alert: false,
      countertrend_message: null,
      timeframes: [
        {
          timeframe: "15min",
          trend_score: 0.8,
          bias: "BULLISH",
          ema_alignment: "9>21>50",
          rsi_14: 61,
          adx_14: 28,
          supertrend: "BULLISH",
          regime: "TRENDING",
          as_of_candle: "2026-12-15T12:00:00.000Z",
        },
      ],
    };
    const indicators: IndicatorsLatestPayload = {
      timeframe: "15min",
      as_of_candle: "2026-12-15T12:00:00.000Z",
      volume_type: "tick",
      values: {
        ema_9: 2665,
        ema_21: 2660,
        ema_50: 2652,
        rsi_14: 61,
        macd_hist: 0.5,
        vwap: 2659,
        close: 2666,
      },
    };
    const structure: StructurePayload = {
      timeframe: "15min",
      as_of_candle: "2026-12-15T12:00:00.000Z",
      trend: "BULLISH",
      swings: [],
      breaks: [
        {
          timestamp: "2026-12-15T11:45:00.000Z",
          kind: "BOS",
          direction: "BULLISH",
          level: 2664,
        },
      ],
    };

    const factors = computeReasoningFactors({
      macro,
      mtf,
      indicators,
      structure,
    });
    expect(factors).toHaveLength(4);
    expect(factors.every((f) => f.direction === "BULLISH")).toBe(true);
    expect(factors.every((f) => f.scorePct !== null && f.scorePct > 0)).toBe(
      true
    );
  });
});
