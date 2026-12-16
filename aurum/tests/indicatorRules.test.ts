import { describe, expect, it } from "vitest";
import {
  evaluateIndicatorTable,
  interpretAdx,
  interpretBollingerPctB,
  interpretEmaStack,
  interpretMacd,
  interpretRsi,
  interpretSupertrend,
  interpretTickVolumeRatio,
  interpretVwapPosition,
} from "../shared/indicatorRules.ts";

describe("shared/indicatorRules — deterministic plain-English technical interpretations", () => {
  it("classifies RSI regimes deterministically", () => {
    expect(interpretRsi(74.2).tone).toBe("BEARISH");
    expect(interpretRsi(74.2).text).toContain("Overbought");
    expect(interpretRsi(24.5).tone).toBe("BULLISH");
    expect(interpretRsi(24.5).text).toContain("Oversold");
    expect(interpretRsi(58.0).tone).toBe("BULLISH");
    expect(interpretRsi(42.0).tone).toBe("BEARISH");
    expect(interpretRsi(50.0).tone).toBe("NEUTRAL");
    expect(interpretRsi(null).tone).toBe("UNAVAILABLE");
  });

  it("interprets EMA stack, ADX, MACD, Supertrend, BB %B, and Session VWAP", () => {
    expect(interpretEmaStack(2660, 2655, 2648).tone).toBe("BULLISH");
    expect(interpretEmaStack(2620, 2630, 2645).tone).toBe("BEARISH");
    expect(interpretAdx(32.5).text).toContain("Active trending regime");
    expect(interpretMacd(0.5, 1.4).tone).toBe("BULLISH");
    expect(interpretSupertrend(-1).tone).toBe("BEARISH");
    expect(interpretBollingerPctB(1.05).tone).toBe("BEARISH");
    expect(interpretVwapPosition(2662, 2658).tone).toBe("BULLISH");
  });

  it("explicitly disables Tick Volume interpretation when volume_type === 'none'", () => {
    const disabled = interpretTickVolumeRatio(1.8, "none");
    expect(disabled.tone).toBe("UNAVAILABLE");
    expect(disabled.text).toContain("Disabled");

    const active = interpretTickVolumeRatio(1.8, "tick");
    expect(active.tone).toBe("BULLISH");
    expect(active.text).toContain("Elevated OANDA tick activity");

    const table = evaluateIndicatorTable(
      {
        ema_9: 2660,
        ema_20: 2655,
        ema_50: 2650,
        ema_200: 2630,
        rsi_14: 61.5,
        adx_14: 28.4,
        atr_14: 6.25,
        vwap: 2657,
        volume_ratio: 1.1,
      },
      "tick",
      2662
    );
    expect(table.length).toBeGreaterThanOrEqual(8);
    expect(
      table.some(
        (r) => r.key === "tick_volume_ratio" && r.tone === "NEUTRAL"
      )
    ).toBe(true);
  });
});
