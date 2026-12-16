import type { IndicatorValueMap, VolumeType } from "./contracts.ts";

export type SignalTone = "BULLISH" | "BEARISH" | "NEUTRAL" | "UNAVAILABLE";

export interface IndicatorRuleEvaluation {
  key: string;
  label: string;
  category: "trend" | "momentum" | "volatility" | "volume";
  formattedValue: string;
  tone: SignalTone;
  ruleText: string;
}

export function readNumeric(
  values: IndicatorValueMap | null | undefined,
  keys: readonly string[]
): number | null {
  if (!values) return null;
  for (const key of keys) {
    const raw = values[key];
    if (typeof raw === "number" && Number.isFinite(raw)) {
      return raw;
    }
    if (typeof raw === "string" && raw.trim() !== "") {
      const n = Number(raw);
      if (Number.isFinite(n)) return n;
    }
  }
  return null;
}

export function readString(
  values: IndicatorValueMap | null | undefined,
  keys: readonly string[]
): string | null {
  if (!values) return null;
  for (const key of keys) {
    const raw = values[key];
    if (typeof raw === "string" && raw.trim() !== "") {
      return raw.trim();
    }
  }
  return null;
}

export function interpretRsi(rsi: number | null): {
  tone: SignalTone;
  text: string;
} {
  if (rsi === null) {
    return { tone: "UNAVAILABLE", text: "RSI (14) unavailable." };
  }
  if (rsi >= 70) {
    return {
      tone: "BEARISH",
      text: `Overbought (${rsi.toFixed(1)} ≥ 70); elevated mean-reversion risk.`,
    };
  }
  if (rsi <= 30) {
    return {
      tone: "BULLISH",
      text: `Oversold (${rsi.toFixed(1)} ≤ 30); potential bounce zone.`,
    };
  }
  if (rsi >= 55) {
    return {
      tone: "BULLISH",
      text: `Constructive bullish momentum (${rsi.toFixed(1)} in 55–70 headroom).`,
    };
  }
  if (rsi <= 45) {
    return {
      tone: "BEARISH",
      text: `Bearish momentum bias (${rsi.toFixed(1)} in 30–45 zone).`,
    };
  }
  return {
    tone: "NEUTRAL",
    text: `Balanced neutral momentum (${rsi.toFixed(1)} near 50 midline).`,
  };
}

export function interpretAdx(adx: number | null): {
  tone: SignalTone;
  text: string;
} {
  if (adx === null) {
    return { tone: "UNAVAILABLE", text: "ADX (14) unavailable." };
  }
  if (adx >= 40) {
    return {
      tone: "BULLISH",
      text: `Very strong directional trend (ADX ${adx.toFixed(1)} ≥ 40).`,
    };
  }
  if (adx >= 25) {
    return {
      tone: "BULLISH",
      text: `Active trending regime (ADX ${adx.toFixed(1)} ≥ 25).`,
    };
  }
  if (adx >= 20) {
    return {
      tone: "NEUTRAL",
      text: `Emerging trend / transitional strength (ADX ${adx.toFixed(1)}).`,
    };
  }
  return {
    tone: "NEUTRAL",
    text: `Weak trend / range-bound conditions (ADX ${adx.toFixed(1)} < 20).`,
  };
}

export function interpretEmaStack(
  ema9: number | null,
  ema20: number | null,
  ema50: number | null
): { tone: SignalTone; text: string } {
  if (ema9 === null || ema20 === null) {
    return { tone: "UNAVAILABLE", text: "EMA alignment unavailable." };
  }
  if (ema50 !== null) {
    if (ema9 > ema20 && ema20 > ema50) {
      return {
        tone: "BULLISH",
        text: "Full bullish EMA stack (EMA 9 > EMA 20 > EMA 50).",
      };
    }
    if (ema9 < ema20 && ema20 < ema50) {
      return {
        tone: "BEARISH",
        text: "Full bearish EMA stack (EMA 9 < EMA 20 < EMA 50).",
      };
    }
    return {
      tone: "NEUTRAL",
      text: "Mixed EMA stack; short and medium averages are not aligned.",
    };
  }
  if (ema9 > ema20) {
    return {
      tone: "BULLISH",
      text: "Short-term bullish crossover (EMA 9 above EMA 20).",
    };
  }
  if (ema9 < ema20) {
    return {
      tone: "BEARISH",
      text: "Short-term bearish crossover (EMA 9 below EMA 20).",
    };
  }
  return { tone: "NEUTRAL", text: "EMA 9 and EMA 20 are flat." };
}

export function interpretMacd(
  macdHist: number | null,
  macdLine: number | null
): { tone: SignalTone; text: string } {
  if (macdHist === null) {
    return { tone: "UNAVAILABLE", text: "MACD (12,26,9) unavailable." };
  }
  if (macdHist > 0) {
    return {
      tone: "BULLISH",
      text:
        macdLine !== null && macdLine > 0
          ? `Positive histogram (+${macdHist.toFixed(3)}) above zero line.`
          : `Positive histogram (+${macdHist.toFixed(3)}) building upside momentum.`,
    };
  }
  if (macdHist < 0) {
    return {
      tone: "BEARISH",
      text:
        macdLine !== null && macdLine < 0
          ? `Negative histogram (${macdHist.toFixed(3)}) below zero line.`
          : `Negative histogram (${macdHist.toFixed(3)}) fading momentum.`,
    };
  }
  return { tone: "NEUTRAL", text: "MACD histogram flat at zero." };
}

export function interpretSupertrend(
  dir: number | string | null
): { tone: SignalTone; text: string } {
  if (dir === null) {
    return { tone: "UNAVAILABLE", text: "Supertrend unavailable." };
  }
  if (
    dir === 1 ||
    (typeof dir === "string" && dir.toUpperCase().includes("BULL"))
  ) {
    return {
      tone: "BULLISH",
      text: "Price holding above Supertrend trailing support.",
    };
  }
  if (
    dir === -1 ||
    (typeof dir === "string" && dir.toUpperCase().includes("BEAR"))
  ) {
    return {
      tone: "BEARISH",
      text: "Price trading below Supertrend trailing resistance.",
    };
  }
  return { tone: "NEUTRAL", text: "Supertrend state neutral." };
}

export function interpretBollingerPctB(pctB: number | null): {
  tone: SignalTone;
  text: string;
} {
  if (pctB === null) {
    return { tone: "UNAVAILABLE", text: "Bollinger %B unavailable." };
  }
  if (pctB > 1) {
    return {
      tone: "BEARISH",
      text: `Above upper Bollinger Band (%B ${pctB.toFixed(2)}); stretched extension.`,
    };
  }
  if (pctB < 0) {
    return {
      tone: "BULLISH",
      text: `Below lower Bollinger Band (%B ${pctB.toFixed(2)}); stretched downside.`,
    };
  }
  if (pctB >= 0.65) {
    return {
      tone: "BULLISH",
      text: `Upper-band trend channel (%B ${pctB.toFixed(2)}).`,
    };
  }
  if (pctB <= 0.35) {
    return {
      tone: "BEARISH",
      text: `Lower-band pressure (%B ${pctB.toFixed(2)}).`,
    };
  }
  return {
    tone: "NEUTRAL",
    text: `Mid-band equilibrium (%B ${pctB.toFixed(2)}).`,
  };
}

export function interpretVwapPosition(
  price: number | null,
  vwap: number | null
): { tone: SignalTone; text: string } {
  if (price === null || vwap === null) {
    return { tone: "UNAVAILABLE", text: "Session VWAP comparison unavailable." };
  }
  const diff = price - vwap;
  if (diff > 0.25) {
    return {
      tone: "BULLISH",
      text: `Trading +$${diff.toFixed(2)} above Session VWAP ($${vwap.toFixed(2)}).`,
    };
  }
  if (diff < -0.25) {
    return {
      tone: "BEARISH",
      text: `Trading -$${Math.abs(diff).toFixed(2)} below Session VWAP ($${vwap.toFixed(2)}).`,
    };
  }
  return {
    tone: "NEUTRAL",
    text: `Pinned near Session VWAP ($${vwap.toFixed(2)}).`,
  };
}

export function interpretTickVolumeRatio(
  ratio: number | null,
  volumeType: VolumeType
): { tone: SignalTone; text: string } {
  if (volumeType === "none") {
    return {
      tone: "UNAVAILABLE",
      text: "Disabled — current provider does not supply tick volume.",
    };
  }
  if (ratio === null) {
    return { tone: "UNAVAILABLE", text: "Tick volume ratio unavailable." };
  }
  if (ratio >= 1.5) {
    return {
      tone: "BULLISH",
      text: `Elevated OANDA tick activity (${ratio.toFixed(2)}x 20-bar avg); strong participation.`,
    };
  }
  if (ratio <= 0.65) {
    return {
      tone: "NEUTRAL",
      text: `Thin OANDA tick activity (${ratio.toFixed(2)}x 20-bar avg); breakout follow-through risk.`,
    };
  }
  return {
    tone: "NEUTRAL",
    text: `Normal OANDA tick participation (${ratio.toFixed(2)}x 20-bar avg).`,
  };
}

/**
 * Evaluates a complete deterministic indicator table from ml-service `/v1/indicators/latest`
 * values without fabricating any missing indicator.
 */
export function evaluateIndicatorTable(
  values: IndicatorValueMap | null | undefined,
  volumeType: VolumeType,
  spotPrice: number | null
): IndicatorRuleEvaluation[] {
  const ema9 = readNumeric(values, ["ema_9", "ema9"]);
  const ema20 = readNumeric(values, ["ema_20", "ema20"]);
  const effectiveSpot = spotPrice ?? readNumeric(values, ["close", "last_close"]);
  const ema50 = readNumeric(values, ["ema_50", "ema50"]);
  const ema200 = readNumeric(values, ["ema_200", "ema200"]);
  const adx14 = readNumeric(values, ["adx_14", "adx14", "adx"]);
  const supertrendRaw =
    readNumeric(values, ["supertrend_dir", "supertrend_direction"]) ??
    readString(values, ["supertrend_bias", "supertrend_state"]);
  const supertrendVal = readNumeric(values, ["supertrend", "supertrend_value"]);

  const rsi14 = readNumeric(values, ["rsi_14", "rsi14", "rsi"]);
  const macdLine = readNumeric(values, ["macd", "macd_line"]);
  const macdHist = readNumeric(values, ["macd_hist", "macd_histogram"]);
  const stochK = readNumeric(values, ["stoch_k", "stochastic_k", "stoch_rsi_k"]);
  const cci20 = readNumeric(values, ["cci_20", "cci20", "cci"]);

  const atr14 = readNumeric(values, ["atr_14", "atr14", "atr"]);
  const atrPct = readNumeric(values, ["atr_pct", "atr_14_pct"]);
  const bbPctB = readNumeric(values, ["bb_pct_b", "bb_percent_b", "bbp"]);
  const bbWidth = readNumeric(values, ["bb_width", "bb_bandwidth", "bbw"]);

  const vwap = readNumeric(values, ["session_vwap", "vwap"]);
  const volRatio = readNumeric(values, ["volume_ratio", "tick_volume_ratio", "rvol", "rvol_20"]);
  const obv = readNumeric(values, ["obv"]);

  const emaEval = interpretEmaStack(ema9, ema20, ema50);
  const adxEval = interpretAdx(adx14);
  const stEval = interpretSupertrend(supertrendRaw);
  const rsiEval = interpretRsi(rsi14);
  const macdEval = interpretMacd(macdHist, macdLine);
  const bbEval = interpretBollingerPctB(bbPctB);
  const vwapEval = interpretVwapPosition(effectiveSpot, vwap);
  const volEval = interpretTickVolumeRatio(volRatio, volumeType);

  return [
    // Trend
    {
      key: "ema_stack",
      label: "EMA 9 / 20 / 50",
      category: "trend",
      formattedValue:
        ema9 !== null && ema20 !== null
          ? `${ema9.toFixed(2)} / ${ema20.toFixed(2)}${ema50 !== null ? ` / ${ema50.toFixed(2)}` : ""}`
          : "—",
      tone: emaEval.tone,
      ruleText: emaEval.text,
    },
    {
      key: "ema_200",
      label: "EMA 200",
      category: "trend",
      formattedValue: ema200 !== null ? `$${ema200.toFixed(2)}` : "—",
      tone:
        ema200 === null || effectiveSpot === null
          ? "UNAVAILABLE"
          : effectiveSpot >= ema200
            ? "BULLISH"
            : "BEARISH",
      ruleText:
        ema200 === null || effectiveSpot === null
          ? "EMA 200 macro filter unavailable."
          : effectiveSpot >= ema200
            ? `Spot trading above EMA 200 (+$${(effectiveSpot - ema200).toFixed(2)}).`
            : `Spot trading below EMA 200 (-$${(ema200 - effectiveSpot).toFixed(2)}).`,
    },
    {
      key: "supertrend",
      label: "Supertrend",
      category: "trend",
      formattedValue: supertrendVal !== null ? `$${supertrendVal.toFixed(2)}` : "—",
      tone: stEval.tone,
      ruleText: stEval.text,
    },
    {
      key: "adx_14",
      label: "ADX (14)",
      category: "trend",
      formattedValue: adx14 !== null ? adx14.toFixed(1) : "—",
      tone: adxEval.tone,
      ruleText: adxEval.text,
    },
    // Momentum
    {
      key: "rsi_14",
      label: "RSI (14)",
      category: "momentum",
      formattedValue: rsi14 !== null ? rsi14.toFixed(1) : "—",
      tone: rsiEval.tone,
      ruleText: rsiEval.text,
    },
    {
      key: "macd_hist",
      label: "MACD Histogram",
      category: "momentum",
      formattedValue:
        macdHist !== null
          ? `${macdHist >= 0 ? "+" : ""}${macdHist.toFixed(3)}`
          : "—",
      tone: macdEval.tone,
      ruleText: macdEval.text,
    },
    {
      key: "stoch_k",
      label: "Stochastic %K",
      category: "momentum",
      formattedValue: stochK !== null ? stochK.toFixed(1) : "—",
      tone:
        stochK === null
          ? "UNAVAILABLE"
          : stochK >= 80
            ? "BEARISH"
            : stochK <= 20
              ? "BULLISH"
              : "NEUTRAL",
      ruleText:
        stochK === null
          ? "Stochastic oscillator unavailable."
          : stochK >= 80
            ? `Overbought (${stochK.toFixed(1)} ≥ 80).`
            : stochK <= 20
              ? `Oversold (${stochK.toFixed(1)} ≤ 20).`
              : `Mid-range stochastic reading (${stochK.toFixed(1)}).`,
    },
    {
      key: "cci_20",
      label: "CCI (20)",
      category: "momentum",
      formattedValue: cci20 !== null ? cci20.toFixed(1) : "—",
      tone:
        cci20 === null
          ? "UNAVAILABLE"
          : cci20 >= 100
            ? "BULLISH"
            : cci20 <= -100
              ? "BEARISH"
              : "NEUTRAL",
      ruleText:
        cci20 === null
          ? "CCI (20) unavailable."
          : cci20 >= 100
            ? `Strong positive cyclical impulse (CCI ${cci20.toFixed(1)} ≥ +100).`
            : cci20 <= -100
              ? `Strong negative cyclical impulse (CCI ${cci20.toFixed(1)} ≤ -100).`
              : `Within normal channel (${cci20.toFixed(1)} between -100 and +100).`,
    },
    // Volatility
    {
      key: "atr_14",
      label: "ATR (14)",
      category: "volatility",
      formattedValue:
        atr14 !== null
          ? `$${atr14.toFixed(2)}${atrPct !== null ? ` (${atrPct.toFixed(2)}%)` : ""}`
          : "—",
      tone: atr14 === null ? "UNAVAILABLE" : "NEUTRAL",
      ruleText:
        atr14 === null
          ? "ATR (14) unavailable."
          : `Average true range per bar is $${atr14.toFixed(2)} (used for stop/target scaling).`,
    },
    {
      key: "bb_pct_b",
      label: "Bollinger %B",
      category: "volatility",
      formattedValue: bbPctB !== null ? bbPctB.toFixed(2) : "—",
      tone: bbEval.tone,
      ruleText: bbEval.text,
    },
    {
      key: "bb_width",
      label: "Bollinger Width",
      category: "volatility",
      formattedValue: bbWidth !== null ? `${(bbWidth * 100).toFixed(2)}%` : "—",
      tone: bbWidth === null ? "UNAVAILABLE" : "NEUTRAL",
      ruleText:
        bbWidth === null
          ? "Bollinger Bandwidth unavailable."
          : bbWidth < 0.004
            ? "Tight volatility squeeze; watch for directional expansion."
            : "Normal-to-expanded band width.",
    },
    // Tick Volume & VWAP
    {
      key: "session_vwap",
      label: "Session VWAP",
      category: "volume",
      formattedValue:
        volumeType === "none"
          ? "Disabled"
          : vwap !== null
            ? `$${vwap.toFixed(2)}`
            : "—",
      tone: volumeType === "none" ? "UNAVAILABLE" : vwapEval.tone,
      ruleText:
        volumeType === "none"
          ? "Disabled — requires OANDA tick volume."
          : vwapEval.text,
    },
    {
      key: "tick_volume_ratio",
      label: "Tick Volume Ratio",
      category: "volume",
      formattedValue:
        volumeType === "none"
          ? "Disabled"
          : volRatio !== null
            ? `${volRatio.toFixed(2)}x`
            : "—",
      tone: volEval.tone,
      ruleText: volEval.text,
    },
    {
      key: "obv",
      label: "Tick OBV",
      category: "volume",
      formattedValue:
        volumeType === "none"
          ? "Disabled"
          : obv !== null
            ? Math.round(obv).toLocaleString()
            : "—",
      tone:
        volumeType === "none" || obv === null ? "UNAVAILABLE" : "NEUTRAL",
      ruleText:
        volumeType === "none"
          ? "Disabled — requires OANDA tick volume."
          : obv === null
            ? "On-Balance Tick Volume unavailable."
            : "Cumulative OANDA tick-volume flow.",
    },
  ];
}
