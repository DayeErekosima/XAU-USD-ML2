import { useCallback, useEffect, useState } from "react";
import type { ForecastOverlay, Horizon } from "../../shared/contracts.ts";

export interface LivePredictionRecord {
  id?: string;
  horizon: Horizon;
  model_status?: string;
  reference_candle_ts?: string;
  target_candle_ts?: string;
  reference_price: number;
  predicted_close: number;
  interval_low?: number;
  interval_high?: number;
  interval_80?: { low: number; high: number };
  expected_move_usd: number;
  expected_move_pct: number;
  p_up?: number;
  p_neutral?: number;
  p_down?: number;
  probabilities?: { up: number; neutral: number; down: number };
  direction: "BULLISH" | "BEARISH" | "NEUTRAL";
  confidence_score: number;
  tier: string;
  decision: "BUY" | "SELL" | "NO_TRADE";
  disagreement?: number;
  confluence?: {
    state?: string;
    hourly_direction?: string | null;
    hourly_confidence?: number | null;
    daily_direction?: string | null;
  };
  gates?: Array<{ name: string; passed: boolean; value: unknown; threshold: unknown; reason: string }>;
  trade_setup?: {
    direction: "BUY" | "SELL";
    entry_price: number;
    stop_loss: number;
    take_profit_1: number;
    take_profit_2: number;
    take_profit_3: number;
    risk_reward_tp1: number;
    invalidation?: string[];
  } | null;
  per_model?: Record<string, { weight: number; probabilities: { up: number; neutral: number; down: number }; expected_move_usd: number }>;
  status?: string;
  outcome?: string | null;
  actual_close?: number | null;
}

function toForecastOverlay(rec: LivePredictionRecord | null): ForecastOverlay | null {
  if (!rec || rec.model_status === "NOT_TRAINED" || rec.model_status === "UNAVAILABLE") {
    return null;
  }
  const low = rec.interval_low ?? rec.interval_80?.low ?? rec.predicted_close;
  const high = rec.interval_high ?? rec.interval_80?.high ?? rec.predicted_close;
  const pUp = rec.p_up ?? rec.probabilities?.up ?? 0;
  const pDown = rec.p_down ?? rec.probabilities?.down ?? 0;
  const dirSum = Math.max(pUp + pDown, 1e-6);
  const directionalProbPct = Math.round((Math.max(pUp, pDown) / dirSum) * 1000) / 10;
  const slDist = rec.trade_setup
    ? Math.abs(rec.trade_setup.entry_price - rec.trade_setup.stop_loss)
    : null;
  return {
    direction: rec.direction,
    decision: rec.decision,
    horizonMinutes: rec.horizon === "1h" ? 60 : 15,
    entryPrice: rec.reference_price,
    targetPrice: rec.predicted_close,
    expectedMoveUsd: rec.expected_move_usd,
    directionalProbPct,
    intervalLow: low,
    intervalHigh: high,
    takeProfit: rec.trade_setup ? rec.trade_setup.take_profit_1 : null,
    stopLoss: rec.trade_setup ? rec.trade_setup.stop_loss : null,
    slDistanceUsd: slDist,
    structureBasis: (rec.trade_setup as { structure_basis?: string } | null)?.structure_basis ?? null,
    macroTrendNotice: (rec.confluence as { macro_trend_notice?: string } | null)?.macro_trend_notice ?? null,
    asOfCandle: rec.reference_candle_ts ?? rec.target_candle_ts ?? null,
    confidencePct: rec.confidence_score,
    modelStatus: "TRAINED",
  };
}

export function useLivePrediction(opts: {
  baseUrl: string;
  horizon: Horizon;
  closedCandleSeq: number;
}) {
  const { baseUrl, horizon, closedCandleSeq } = opts;
  const [prediction, setPrediction] = useState<LivePredictionRecord | null>(null);
  const [loading, setLoading] = useState(false);

  const fetchLatest = useCallback(
    async (triggerRun = false) => {
      setLoading(true);
      try {
        const cleanBase = baseUrl.replace(/\/+$/, "");
        if (triggerRun) {
          await fetch(`${cleanBase}/api/predictions/run?horizon=both`, { method: "POST" }).catch(() => undefined);
        }
        const res = await fetch(`${cleanBase}/api/predictions/latest?horizon=${horizon}`);
        if (!res.ok) return;
        const body = await res.json();
        if (body?.ok && body.data) {
          setPrediction(body.data as LivePredictionRecord);
        }
      } catch {
        // Keep last valid state cleanly
      } finally {
        setLoading(false);
      }
    },
    [baseUrl, horizon]
  );

  useEffect(() => {
    void fetchLatest(false);
  }, [fetchLatest]);

  useEffect(() => {
    if (closedCandleSeq > 0) {
      void fetchLatest(true);
    }
  }, [closedCandleSeq, fetchLatest]);

  return {
    prediction,
    forecastOverlay: toForecastOverlay(prediction),
    loading,
    refresh: () => fetchLatest(true),
  };
}
