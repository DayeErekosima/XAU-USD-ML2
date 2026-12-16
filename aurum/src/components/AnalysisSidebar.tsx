import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bell,
  BellOff,
  BrainCircuit,
  CalendarClock,
  Clock,
  ShieldAlert,
} from "lucide-react";
import { CONFIDENCE_DISCLAIMER_TEXT } from "../../shared/constants.ts";
import type {
  AnalysisSnapshotPayload,
  ContextStatusPayload,
  EventRiskPayload,
  ForecastOverlay,
  Horizon,
  IndicatorsLatestPayload,
  MacroContextPayload,
  MtfAnalysisPayload,
  StructurePayload,
} from "../../shared/contracts.ts";
import type { ServiceReadiness } from "../hooks/useAnalysisContext.ts";

export type FactorDirection = "BULLISH" | "BEARISH" | "NEUTRAL" | "UNAVAILABLE";

export interface ReasoningFactor {
  id: string;
  label: string;
  direction: FactorDirection;
  /** Magnitude 0..100 derived strictly from real computed inputs, or null when unavailable. */
  scorePct: number | null;
  summary: string;
}

export interface ComputeReasoningInput {
  macro: MacroContextPayload | null;
  mtf: MtfAnalysisPayload | null;
  indicators: IndicatorsLatestPayload | null;
  structure: StructurePayload | null;
}

function asFiniteNumber(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * Pure deterministic computation of the 4 sidebar reasoning factor bars
 * strictly from real Steps 6-9 endpoints. Never fabricates values when offline.
 */
export function computeReasoningFactors(
  input: ComputeReasoningInput
): ReasoningFactor[] {
  const { macro, mtf, indicators, structure } = input;

  // 1. 10Y Real Yield (DFII10) & Broad USD (DTWEXBGS) — inverse gold drivers
  let macroFactor: ReasoningFactor = {
    id: "macro_yield_usd",
    label: "10Y Real Yield & Broad USD",
    direction: "UNAVAILABLE",
    scorePct: null,
    summary: "Unavailable",
  };
  if (macro && macro.series.length > 0) {
    const dfii10 = macro.series.find((s) => s.series_id === "DFII10");
    const usd = macro.series.find((s) => s.series_id === "DTWEXBGS");
    const yDelta = dfii10?.daily_change ?? null;
    const uDelta = usd?.daily_change ?? null;

    if (yDelta !== null || uDelta !== null) {
      // Negative delta in real yield or USD is supportive (positive) for XAU/USD
      let composite = 0;
      let parts = 0;
      const notes: string[] = [];

      if (yDelta !== null && dfii10?.latest_value !== null && dfii10) {
        // 10 bps move (~0.10) = strong signal
        composite += clamp(-yDelta / 0.12, -1, 1);
        parts += 1;
        notes.push(
          `10Y Real ${dfii10.latest_value.toFixed(2)}% (${yDelta >= 0 ? "+" : ""}${yDelta.toFixed(2)})`
        );
      }
      if (uDelta !== null && usd?.latest_value !== null && usd) {
        // 0.8 pt daily Broad USD move = strong signal
        composite += clamp(-uDelta / 0.8, -1, 1);
        parts += 1;
        notes.push(
          `Broad USD ${usd.latest_value.toFixed(2)} (${uDelta >= 0 ? "+" : ""}${uDelta.toFixed(2)})`
        );
      }

      const avg = parts > 0 ? composite / parts : 0;
      const mag = Math.round(clamp(Math.abs(avg) * 100, 15, 100));
      const direction: FactorDirection =
        avg > 0.12 ? "BULLISH" : avg < -0.12 ? "BEARISH" : "NEUTRAL";

      macroFactor = {
        id: "macro_yield_usd",
        label: "10Y Real Yield & Broad USD",
        direction,
        scorePct: direction === "NEUTRAL" ? 50 : mag,
        summary: notes.join(" · "),
      };
    }
  }

  // 2. 4-Timeframe & Daily (1D) Alignment (/api/analysis/mtf)
  let mtfFactor: ReasoningFactor = {
    id: "mtf_alignment",
    label: "4-Timeframe & Daily (1D) Alignment",
    direction: "UNAVAILABLE",
    scorePct: null,
    summary: "Unavailable",
  };
  if (mtf && mtf.timeframes.length > 0) {
    const bullCount = mtf.timeframes.filter((t) => t.bias === "BULLISH").length;
    const bearCount = mtf.timeframes.filter((t) => t.bias === "BEARISH").length;
    const score =
      mtf.alignment_score !== null
        ? Math.round(clamp(Math.abs(mtf.alignment_score) * 100, 15, 100))
        : Math.round(
            (Math.max(bullCount, bearCount) / Math.max(1, mtf.timeframes.length)) *
              100
          );

    const direction: FactorDirection =
      mtf.overall_alignment === "STRONG_BULLISH" ||
      mtf.overall_alignment === "BULLISH"
        ? "BULLISH"
        : mtf.overall_alignment === "STRONG_BEARISH" ||
            mtf.overall_alignment === "BEARISH"
          ? "BEARISH"
          : "NEUTRAL";

    const dailyTag =
      mtf.daily_bias !== "UNKNOWN" ? `1D ${mtf.daily_bias}` : "1D n/a";
    const counterTag = mtf.countertrend_alert ? " · Countertrend" : "";

    mtfFactor = {
      id: "mtf_alignment",
      label: "4-Timeframe & Daily (1D) Alignment",
      direction,
      scorePct: score,
      summary: `${mtf.overall_alignment.replace("_", " ")} (${bullCount}B/${bearCount}S · ${dailyTag})${counterTag}`,
    };
  }

  // 3. EMA & Trend Structure (/api/analysis/indicators/latest + /api/analysis/structure)
  let emaStructFactor: ReasoningFactor = {
    id: "ema_trend_structure",
    label: "EMA & Trend Structure",
    direction: "UNAVAILABLE",
    scorePct: null,
    summary: "Unavailable",
  };
  const vals = indicators?.values ?? null;
  const ema9 = asFiniteNumber(vals?.ema_9);
  const ema21 = asFiniteNumber(vals?.ema_21);
  const ema50 = asFiniteNumber(vals?.ema_50);
  const structTrend = structure?.trend ?? "UNKNOWN";

  if ((ema9 !== null && ema21 !== null) || structTrend !== "UNKNOWN") {
    let score = 0;
    const notes: string[] = [];

    if (ema9 !== null && ema21 !== null) {
      if (ema9 > ema21) {
        score += ema50 !== null && ema21 > ema50 ? 2 : 1;
        notes.push(ema50 !== null && ema21 > ema50 ? "EMA 9>21>50" : "EMA 9>21");
      } else if (ema9 < ema21) {
        score -= ema50 !== null && ema21 < ema50 ? 2 : 1;
        notes.push(ema50 !== null && ema21 < ema50 ? "EMA 9<21<50" : "EMA 9<21");
      } else {
        notes.push("EMA flat");
      }
    }

    if (structTrend === "BULLISH") {
      score += 1;
      notes.push("Struct Bullish");
    } else if (structTrend === "BEARISH") {
      score -= 1;
      notes.push("Struct Bearish");
    } else if (structTrend === "RANGING") {
      notes.push("Struct Ranging");
    }

    const latestBreak = structure?.breaks[structure.breaks.length - 1];
    if (latestBreak) {
      notes.push(`${latestBreak.kind} ${latestBreak.direction}`);
    }

    const direction: FactorDirection =
      score > 0 ? "BULLISH" : score < 0 ? "BEARISH" : "NEUTRAL";
    const pct = Math.round(clamp((Math.abs(score) / 3) * 100, 30, 100));

    emaStructFactor = {
      id: "ema_trend_structure",
      label: "EMA & Trend Structure",
      direction,
      scorePct: direction === "NEUTRAL" ? 50 : pct,
      summary: notes.join(" · "),
    };
  }

  // 4. Momentum & VWAP Headroom (RSI 14, MACD Hist, Session VWAP)
  let momFactor: ReasoningFactor = {
    id: "momentum_vwap",
    label: "Momentum & VWAP Headroom",
    direction: "UNAVAILABLE",
    scorePct: null,
    summary: "Unavailable",
  };
  const rsi14 = asFiniteNumber(vals?.rsi_14);
  const macdHist = asFiniteNumber(vals?.macd_hist);
  const vwap = asFiniteNumber(vals?.vwap);
  const close = asFiniteNumber(vals?.close);

  if (rsi14 !== null || macdHist !== null || (vwap !== null && close !== null)) {
    let score = 0;
    const notes: string[] = [];

    if (rsi14 !== null) {
      if (rsi14 >= 55 && rsi14 <= 72) score += 1;
      else if (rsi14 > 72) score -= 0.5; // stretched upside headroom
      else if (rsi14 <= 45 && rsi14 >= 28) score -= 1;
      else if (rsi14 < 28) score += 0.5; // stretched downside
      notes.push(`RSI ${rsi14.toFixed(1)}`);
    }

    if (macdHist !== null) {
      score += macdHist > 0 ? 1 : macdHist < 0 ? -1 : 0;
      notes.push(`MACD ${macdHist >= 0 ? "+" : ""}${macdHist.toFixed(2)}`);
    }

    if (vwap !== null && close !== null) {
      const diff = close - vwap;
      score += diff > 0 ? 1 : diff < 0 ? -1 : 0;
      notes.push(
        diff >= 0
          ? `+$${diff.toFixed(2)} vs VWAP`
          : `-$${Math.abs(diff).toFixed(2)} vs VWAP`
      );
    }

    const direction: FactorDirection =
      score > 0.3 ? "BULLISH" : score < -0.3 ? "BEARISH" : "NEUTRAL";
    const pct = Math.round(clamp((Math.abs(score) / 3) * 100, 28, 100));

    momFactor = {
      id: "momentum_vwap",
      label: "Momentum & VWAP Headroom",
      direction,
      scorePct: direction === "NEUTRAL" ? 50 : pct,
      summary: notes.join(" · "),
    };
  }

  return [macroFactor, mtfFactor, emaStructFactor, momFactor];
}

function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  if (hrs > 0) {
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function formatRiskReward(overlay: ForecastOverlay | null): string {
  if (
    !overlay ||
    overlay.direction === "NEUTRAL" ||
    overlay.takeProfit === null ||
    overlay.takeProfit === undefined ||
    overlay.stopLoss === null ||
    overlay.stopLoss === undefined
  ) {
    return "No Trade";
  }
  const reward = Math.abs(overlay.takeProfit - overlay.entryPrice);
  const risk = Math.abs(overlay.entryPrice - overlay.stopLoss);
  if (risk <= 0) return "—";
  return `1:${(reward / risk).toFixed(1)}`;
}

export interface AnalysisSidebarProps {
  horizon: Horizon;
  onChangeHorizon: (next: Horizon) => void;
  /** Strictly null until Step 14 registers trained models. */
  forecastOverlay: ForecastOverlay | null;
  mlStatus: ServiceReadiness;
  snapshot: AnalysisSnapshotPayload | null;
  indicatorsLatest: IndicatorsLatestPayload | null;
  mtf: MtfAnalysisPayload | null;
  structure: StructurePayload | null;
  macro: MacroContextPayload | null;
  eventRisk: EventRiskPayload | null;
  contextStatus: ContextStatusPayload | null;
  marketOpen: boolean;
  nextOpenIso: string | null;
  clockOffsetMs: number;
  onOpenSettings?: () => void;
}

export function AnalysisSidebar({
  horizon,
  onChangeHorizon,
  forecastOverlay,
  mlStatus,
  snapshot,
  indicatorsLatest,
  mtf,
  structure,
  macro,
  eventRisk,
  contextStatus,
  marketOpen,
  nextOpenIso,
  clockOffsetMs,
  onOpenSettings,
}: AnalysisSidebarProps) {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [alarmOn, setAlarmOn] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("aurum.signalAlarm") !== "off";
    } catch {
      return true;
    }
  });
  const [demoBalance, setDemoBalance] = useState<number>(() => {
    try {
      const saved = Number(window.localStorage.getItem("aurum.demoBalance"));
      return Number.isFinite(saved) && saved > 0 ? saved : 1000;
    } catch {
      return 1000;
    }
  });
  const lastAlertKeyRef = useRef<string | null>(null);

  const playSignalChime = () => {
    try {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      const now = ctx.currentTime;
      [587.33, 880].forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + idx * 0.14);
        gain.gain.setValueAtTime(0.14, now + idx * 0.14);
        gain.gain.exponentialRampToValueAtTime(0.001, now + idx * 0.14 + 0.28);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + idx * 0.14);
        osc.stop(now + idx * 0.14 + 0.3);
      });
    } catch {
      // Audio playback blocked before user gesture
    }
  };

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1_000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    if (!alarmOn || !forecastOverlay) return;
    const isActiveTrade =
      forecastOverlay.decision === "BUY" || forecastOverlay.decision === "SELL";
    if (!isActiveTrade) return;
    const alertKey = `${horizon}:${forecastOverlay.asOfCandle ?? ""}:${forecastOverlay.decision}`;
    if (lastAlertKeyRef.current === alertKey) return;
    lastAlertKeyRef.current = alertKey;
    playSignalChime();
    if (typeof Notification !== "undefined" && Notification.permission === "granted") {
      new Notification(`AURUM ${horizon.toUpperCase()} ${forecastOverlay.decision} XAU/USD`, {
        body: `Target $${forecastOverlay.targetPrice.toFixed(2)} · TP $${forecastOverlay.takeProfit?.toFixed(2) ?? "—"} · SL $${forecastOverlay.stopLoss?.toFixed(2) ?? "—"}`,
      });
    }
  }, [alarmOn, forecastOverlay, horizon]);

  const toggleAlarm = () => {
    const next = !alarmOn;
    setAlarmOn(next);
    try {
      window.localStorage.setItem("aurum.signalAlarm", next ? "on" : "off");
    } catch {
      // ignore
    }
    if (next) {
      playSignalChime();
      if (typeof Notification !== "undefined" && Notification.permission === "default") {
        void Notification.requestPermission();
      }
    }
  };

  const handleBalanceChange = (raw: string) => {
    const val = Number(raw);
    if (Number.isFinite(val) && val >= 0) {
      setDemoBalance(val);
      try {
        window.localStorage.setItem("aurum.demoBalance", String(val));
      } catch {
        // ignore
      }
    }
  };

  const syncedNowMs = nowMs + clockOffsetMs;
  const rem15mMs = 900_000 - (syncedNowMs % 900_000);
  const rem1hMs = 3_600_000 - (syncedNowMs % 3_600_000);

  const isTrained = forecastOverlay !== null;
  const isTradeSignal =
    forecastOverlay !== null &&
    (forecastOverlay.decision === "BUY" ||
      forecastOverlay.decision === "SELL" ||
      (forecastOverlay.decision === undefined && forecastOverlay.direction !== "NEUTRAL"));
  const maxRiskUsd = demoBalance * 0.03;
  const slDist =
    forecastOverlay?.slDistanceUsd ??
    (forecastOverlay?.stopLoss != null
      ? Math.abs(forecastOverlay.entryPrice - forecastOverlay.stopLoss)
      : null);
  const recommendedLots =
    isTradeSignal && slDist && slDist > 0 && demoBalance > 0
      ? Math.max(0.01, Math.floor((maxRiskUsd / (slDist * 100)) * 100) / 100)
      : null;
  const confidencePct =
    forecastOverlay?.confidencePct !== null &&
    forecastOverlay?.confidencePct !== undefined
      ? forecastOverlay.confidencePct
      : null;

  const rsiValue = asFiniteNumber(indicatorsLatest?.values.rsi_14);
  const factors = computeReasoningFactors({
    macro,
    mtf,
    indicators: indicatorsLatest,
    structure,
  });

  const signalBadge = !isTrained
    ? {
        label: "Model Not Trained",
        cls: "bg-[#D4AF37]/15 text-[#D4AF37] border-[#D4AF37]/40",
      }
    : forecastOverlay.direction === "BULLISH"
      ? {
          label: "Bullish",
          cls: "bg-[#00C087]/15 text-[#00C087] border-[#00C087]/40",
        }
      : forecastOverlay.direction === "BEARISH"
        ? {
            label: "Bearish",
            cls: "bg-[#F6465D]/15 text-[#F6465D] border-[#F6465D]/40",
          }
        : {
            label: "No Trade",
            cls: "bg-[#151A23] text-[#A0A7B4] border-[#252E3F]",
          };

  const regimeLabel = snapshot?.regime
    ? snapshot.regime.replace(/_/g, " ")
    : mlStatus === "NOT_CONFIGURED"
      ? "Not Configured"
      : "Unavailable";

  const rrLabel = formatRiskReward(forecastOverlay);

  const [pred4h, setPred4h] = useState<{
    model_status: string;
    direction?: string;
    raw_direction?: string;
    directional_odds_pct?: number;
    predicted_4h_close_raw?: number;
    raw_regressor_move_usd?: number;
    atr_4h_expansion_target?: number;
    interval_80?: { low: number; high: number };
    as_of_4h_candle?: string;
  } | null>(null);

  useEffect(() => {
    let active = true;
    const load4h = async () => {
      try {
        const res = await fetch("/api/predictions/4h");
        const body = await res.json();
        if (active && body?.ok && body.data) {
          setPred4h(body.data);
        }
      } catch {
        // non-fatal
      }
    };
    void load4h();
    const id = setInterval(() => void load4h(), 60_000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  return (
    <aside
      aria-label="Quantitative Analysis & Forecast Sidebar"
      className="bg-[#111622] border border-white/[0.06] rounded-2xl divide-y divide-white/[0.06]"
    >
      {/* 1. Horizon Toggle (15m | 1H) & ML Signal Bias Pill */}
      <div className="p-4 space-y-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
            <BrainCircuit
              className="w-4 h-4 text-[#D4AF37] shrink-0"
              aria-hidden="true"
            />
            <span>ML Signal Bias</span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={toggleAlarm}
              title={alarmOn ? "Signal alarm active (click to mute)" : "Enable signal alarm chime"}
              className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-[10px] font-mono cursor-pointer transition-colors ${
                alarmOn
                  ? "bg-[#D4AF37]/15 border-[#D4AF37]/50 text-[#D4AF37]"
                  : "bg-[#0B0E14] border-[#252E3F] text-[#A0A7B4] hover:text-white"
              }`}
            >
              {alarmOn ? <Bell className="w-3 h-3" /> : <BellOff className="w-3 h-3" />}
              <span>{alarmOn ? "Alert ON" : "Muted"}</span>
            </button>
            <span className="px-2 py-1 rounded bg-[#0B0E14] border border-[#252E3F] text-[10px] font-mono text-[#D4AF37]">
              1H → 15m
            </span>
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <span
            className={`inline-flex items-center px-2.5 py-1 rounded border font-mono text-xs font-semibold ${signalBadge.cls}`}
          >
            {isTrained && forecastOverlay.decision && forecastOverlay.decision !== "NO_TRADE"
              ? `${forecastOverlay.decision} · ${signalBadge.label}`
              : signalBadge.label}
          </span>
          <span className="font-mono text-[11px] text-[#A0A7B4]">
            {isTrained && forecastOverlay.directionalProbPct != null
              ? `${forecastOverlay.directionalProbPct.toFixed(1)}% 1H ${forecastOverlay.direction === "BEARISH" ? "Bear" : "Bull"}`
              : "1H Bias → 15m Sniper"}
          </span>
        </div>

        {/* 1b. Model Summary — Compact MTF Direction Boxes (15m / 1H / 4H / 1D) */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-semibold text-white">Model Summary</span>
            {pred4h && pred4h.model_status === "TRAINED" && pred4h.predicted_4h_close_raw != null ? (
              <span className="font-mono text-[10px] text-[#A0A7B4]">
                4H Close:{" "}
                <strong className="text-white">
                  ${pred4h.predicted_4h_close_raw.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                </strong>
              </span>
            ) : null}
          </div>
          <div className="grid grid-cols-4 gap-1.5 font-mono">
            {(
              [
                {
                  tf: "15m",
                  dir:
                    mtf?.timeframes?.find((t) => t.timeframe === "15min")?.bias ??
                    "NEUTRAL",
                },
                {
                  tf: "1H",
                  dir: isTrained
                    ? forecastOverlay.direction
                    : mtf?.timeframes?.find((t) => t.timeframe === "1h")?.bias ?? "NEUTRAL",
                },
                {
                  tf: "4H",
                  dir:
                    pred4h?.model_status === "TRAINED" && pred4h.direction
                      ? pred4h.direction
                      : mtf?.timeframes?.find((t) => t.timeframe === "4h")?.bias ?? "NEUTRAL",
                },
                {
                  tf: "1D",
                  dir:
                    mtf?.timeframes?.find((t) => t.timeframe === "1d")?.bias ??
                    "NEUTRAL",
                },
              ] as const
            ).map((item) => {
              const isBull = item.dir === "BULLISH";
              const isBear = item.dir === "BEARISH";
              const boxCls = isBull
                ? "bg-[#00C087]/15 border-[#00C087]/50 text-[#00C087]"
                : isBear
                  ? "bg-[#F6465D]/15 border-[#F6465D]/50 text-[#F6465D]"
                  : "bg-[#0B0E14] border-[#252E3F] text-[#A0A7B4]";
              return (
                <div
                  key={item.tf}
                  className={`rounded border px-2 py-1.5 text-center ${boxCls}`}
                >
                  <div className="text-[10px] font-bold">{item.tf}</div>
                  <div className="text-[9px] uppercase tracking-wider mt-0.5">
                    {isBull ? "Bull" : isBear ? "Bear" : "Flat"}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* 2. Model Confidence Bar */}
        <div className="space-y-1.5 pt-1">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#A0A7B4]">Model confidence</span>
            <span className="font-mono tabular-nums text-[11px] text-[#A0A7B4]">
              {isTrained && confidencePct !== null
                ? `${Math.round(confidencePct)}%`
                : "—"}
            </span>
          </div>
          <div
            role="progressbar"
            aria-label="Model confidence"
            aria-valuenow={
              isTrained && confidencePct !== null
                ? Math.round(confidencePct)
                : 0
            }
            aria-valuemin={0}
            aria-valuemax={100}
            className="h-2 w-full rounded bg-[#0B0E14] border border-[#252E3F] overflow-hidden"
          >
            {isTrained && confidencePct !== null ? (
              <div
                className={`h-full transition-all duration-300 ${
                  forecastOverlay.direction === "BULLISH"
                    ? "bg-[#00C087]"
                    : forecastOverlay.direction === "BEARISH"
                      ? "bg-[#F6465D]"
                      : "bg-[#A0A7B4]"
                }`}
                style={{
                  width: `${clamp(confidencePct, 0, 100)}%`,
                }}
              />
            ) : null}
          </div>
        </div>

        {/* 3. Key Trade Levels (Target, Take Profit, Stop Loss) */}
        <div className="grid grid-cols-3 gap-2 pt-1">
          <div className="p-2.5 rounded bg-[#151A23] border border-[#252E3F]">
            <div className="text-[10px] text-[#A0A7B4]">Target level</div>
            <div className="font-mono text-xs font-semibold text-white tabular-nums mt-1">
              {isTrained ? `$${forecastOverlay.targetPrice.toFixed(2)}` : "—"}
            </div>
            {isTrained && forecastOverlay.expectedMoveUsd != null ? (
              <div className="font-mono text-[10px] text-[#A0A7B4] tabular-nums mt-0.5">
                {forecastOverlay.expectedMoveUsd >= 0 ? "+" : ""}
                ${forecastOverlay.expectedMoveUsd.toFixed(2)}
              </div>
            ) : null}
          </div>

          <div className="p-2.5 rounded bg-[#151A23] border border-[#252E3F]">
            <div className="text-[10px] text-[#A0A7B4]">Take profit</div>
            <div className="font-mono text-xs font-semibold text-[#00C087] tabular-nums mt-1">
              {isTradeSignal &&
              forecastOverlay.takeProfit !== null &&
              forecastOverlay.takeProfit !== undefined
                ? `$${forecastOverlay.takeProfit.toFixed(2)}`
                : "—"}
            </div>
          </div>

          <div className="p-2.5 rounded bg-[#151A23] border border-[#252E3F]">
            <div className="text-[10px] text-[#A0A7B4]">Stop loss</div>
            <div className="font-mono text-xs font-semibold text-[#F6465D] tabular-nums mt-1">
              {isTradeSignal &&
              forecastOverlay.stopLoss !== null &&
              forecastOverlay.stopLoss !== undefined
                ? `$${forecastOverlay.stopLoss.toFixed(2)}`
                : "—"}
            </div>
          </div>
        </div>
      </div>

      {/* 4. Analysis Reasoning with Live RSI Badge & 4 Computed Factor Bars */}
      <div className="p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-xs font-semibold text-white">
            Analysis Reasoning
          </h3>
          <span
            className={`px-2 py-0.5 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[11px] tabular-nums ${
              rsiValue === null
                ? "text-[#A0A7B4]"
                : rsiValue >= 70
                  ? "text-[#F6465D]"
                  : rsiValue <= 30
                    ? "text-[#00C087]"
                    : "text-white"
            }`}
          >
            RSI {rsiValue !== null ? rsiValue.toFixed(1) : "—"}
          </span>
        </div>

        <div className="space-y-3">
          {factors.map((factor) => {
            const barColor =
              factor.direction === "BULLISH"
                ? "bg-[#00C087]"
                : factor.direction === "BEARISH"
                  ? "bg-[#F6465D]"
                  : factor.direction === "NEUTRAL"
                    ? "bg-[#D4AF37]"
                    : "bg-[#252E3F]";

            const dirTextColor =
              factor.direction === "BULLISH"
                ? "text-[#00C087]"
                : factor.direction === "BEARISH"
                  ? "text-[#F6465D]"
                  : factor.direction === "NEUTRAL"
                    ? "text-[#D4AF37]"
                    : "text-[#A0A7B4]";

            return (
              <div key={factor.id} className="space-y-1">
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-white/90 font-medium truncate">
                    {factor.label}
                  </span>
                  <span
                    className={`font-mono text-[10px] uppercase shrink-0 ${dirTextColor}`}
                  >
                    {factor.direction === "UNAVAILABLE"
                      ? "Unavailable"
                      : factor.direction}
                  </span>
                </div>
                <div className="h-1.5 w-full rounded bg-[#0B0E14] border border-[#252E3F] overflow-hidden">
                  {factor.scorePct !== null ? (
                    <div
                      className={`h-full transition-all duration-300 ${barColor}`}
                      style={{ width: `${factor.scorePct}%` }}
                    />
                  ) : null}
                </div>
                <div className="font-mono text-[10px] text-[#A0A7B4] truncate">
                  {factor.summary}
                </div>
              </div>
            );
          })}
        </div>

        {mlStatus !== "OK" && onOpenSettings ? (
          <div className="pt-1 flex items-center justify-between gap-2 text-[10px] text-[#A0A7B4]">
            <span>
              ML Engine:{" "}
              <strong className="font-mono text-[#D4AF37]">{mlStatus}</strong>
            </span>
            <button
              type="button"
              onClick={onOpenSettings}
              className="font-mono text-[#D4AF37] hover:underline cursor-pointer"
            >
              Check Setup
            </button>
          </div>
        ) : null}
      </div>

      {/* 5. Bottom 2-Column Context Row (Market Regime + Risk-Reward Ratio) */}
      <div className="p-4 grid grid-cols-2 gap-3">
        <div className="p-2.5 rounded bg-[#151A23] border border-[#252E3F]">
          <div className="text-[10px] text-[#A0A7B4]">Market Regime</div>
          <div className="mt-1 font-mono text-xs font-semibold text-white uppercase truncate">
            {regimeLabel}
          </div>
        </div>
        <div className="p-2.5 rounded bg-[#151A23] border border-[#252E3F]">
          <div className="text-[10px] text-[#A0A7B4]">Risk-Reward Ratio</div>
          <div className="mt-1 font-mono text-xs font-semibold text-white tabular-nums">
            {rrLabel}
          </div>
        </div>
      </div>

      {/* 6. Dual Candle Countdown & Event-Risk Lockout Alert */}
      <div className="p-4 space-y-3">
        <div className="flex items-center justify-between text-xs">
          <span className="text-[#A0A7B4] flex items-center gap-1.5">
            <Clock className="w-3.5 h-3.5 text-[#D4AF37]" aria-hidden="true" />
            <span>Candle Close Countdown</span>
          </span>
          <span className="font-mono text-[10px] text-[#A0A7B4]">
            {marketOpen ? "OPEN" : "CLOSED"}
          </span>
        </div>

        {marketOpen ? (
          <div className="grid grid-cols-2 gap-2.5 font-mono tabular-nums">
            <div className="px-3 py-2 rounded bg-[#151A23] border border-[#252E3F] flex items-center justify-between">
              <span className="text-[10px] text-[#A0A7B4]">15m</span>
              <span className="text-xs font-semibold text-white">
                {formatDuration(rem15mMs)}
              </span>
            </div>
            <div className="px-3 py-2 rounded bg-[#151A23] border border-[#252E3F] flex items-center justify-between">
              <span className="text-[10px] text-[#A0A7B4]">1H</span>
              <span className="text-xs font-semibold text-white">
                {formatDuration(rem1hMs)}
              </span>
            </div>
          </div>
        ) : (
          <div className="px-3 py-2 rounded bg-[#151A23] border border-[#252E3F] text-[11px] font-mono text-[#A0A7B4]">
            {nextOpenIso
              ? `Next open: ${nextOpenIso.replace("T", " ").slice(0, 16)} UTC`
              : "Gold market closed (NY 17:00 rollover / weekend)"}
          </div>
        )}

        {/* Event-Risk Lockout Banner */}
        {eventRisk?.in_risk_window ? (
          <div
            role="alert"
            className="p-3 rounded-md bg-[#D4AF37]/15 border border-[#D4AF37]/50 space-y-1"
          >
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[#D4AF37]">
              <ShieldAlert className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Event-Risk Lockout Active</span>
            </div>
            <p className="text-[11px] text-white/90 leading-snug">
              {eventRisk.active_events[0]
                ? `${eventRisk.active_events[0].country} ${eventRisk.active_events[0].event} (-${eventRisk.window_minutes_before}m/+${eventRisk.window_minutes_after}m window)`
                : "High-impact US macro release window active."}
            </p>
          </div>
        ) : eventRisk?.next_high_impact ? (
          <div className="px-3 py-2 rounded bg-[#151A23] border border-[#252E3F] flex items-center justify-between gap-2 text-[11px]">
            <span className="text-[#A0A7B4] flex items-center gap-1.5 truncate">
              <CalendarClock
                className="w-3.5 h-3.5 text-[#D4AF37] shrink-0"
                aria-hidden="true"
              />
              <span className="truncate">
                Next: {eventRisk.next_high_impact.country}{" "}
                {eventRisk.next_high_impact.event}
              </span>
            </span>
            <span className="font-mono text-white tabular-nums shrink-0">
              {eventRisk.next_high_impact.minutes_until >= 60
                ? `${Math.floor(eventRisk.next_high_impact.minutes_until / 60)}h ${eventRisk.next_high_impact.minutes_until % 60}m`
                : `${eventRisk.next_high_impact.minutes_until}m`}
            </span>
          </div>
        ) : (
          <div className="px-3 py-2 rounded bg-[#151A23] border border-[#252E3F] flex items-center gap-1.5 text-[11px] text-[#A0A7B4]">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span className="truncate">
              {contextStatus?.finnhub.status === "NOT_CONFIGURED"
                ? "Event Calendar: Finnhub not configured"
                : contextStatus?.finnhub.status === "UNAVAILABLE"
                  ? contextStatus.finnhub.error ?? "Event Calendar unavailable"
                  : "No high-impact US macro events in next 14d"}
            </span>
          </div>
        )}
      </div>
    </aside>
  );
}
