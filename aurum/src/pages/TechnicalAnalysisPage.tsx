import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  Calendar,
  Globe,
  Layers,
  RefreshCw,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip,
  YAxis,
} from "recharts";
import type {
  ContextStatusPayload,
  DataStatus,
  EconomicCalendarPayload,
  EconomicEventImpact,
  IndicatorsLatestPayload,
  LevelsPayload,
  MacroContextPayload,
  MtfAnalysisPayload,
  PatternsPayload,
  RegimeSeriesPayload,
  StructurePayload,
  Timeframe,
} from "../../shared/contracts.ts";
import {
  evaluateIndicatorTable,
  readNumeric,
  type IndicatorRuleEvaluation,
} from "../../shared/indicatorRules.ts";
import type { ServiceReadiness } from "../hooks/useAnalysisContext.ts";
import { apiClient, type ApiCallResult } from "../lib/api.ts";

interface TechnicalAnalysisPageProps {
  dataStatus: DataStatus;
  gatewayBaseUrl: string;
  analysisUpdatedSeq: number;
  onJumpToTimestamp: (isoTimestamp: string) => void;
  onOpenSettings: () => void;
}

const TF_TABS: Array<{ id: Timeframe; label: string }> = [
  { id: "15min", label: "15m" },
  { id: "1h", label: "1H" },
  { id: "4h", label: "4H" },
  { id: "1d", label: "1D Daily" },
];

const CATEGORIES: Array<{
  id: IndicatorRuleEvaluation["category"];
  title: string;
}> = [
  { id: "trend", title: "Trend" },
  { id: "momentum", title: "Momentum" },
  { id: "volatility", title: "Volatility" },
  { id: "volume", title: "Tick Volume" },
];

function classifyMl<T>(res: ApiCallResult<T>): {
  status: ServiceReadiness;
  message: string | null;
} {
  if (res.networkError || !res.envelope) {
    return {
      status: "UNAVAILABLE",
      message: res.networkError ?? "Unable to reach gateway.",
    };
  }
  if (res.envelope.ok) return { status: "OK", message: null };
  if (res.envelope.error.code === "NOT_CONFIGURED") {
    return { status: "NOT_CONFIGURED", message: res.envelope.error.message };
  }
  return { status: "UNAVAILABLE", message: res.envelope.error.message };
}

function biasBadgeClass(bias: string): string {
  if (bias === "STRONG_BULLISH" || bias === "BULLISH") {
    return "bg-[#00C087]/15 text-[#00C087] border-[#00C087]/40";
  }
  if (bias === "STRONG_BEARISH" || bias === "BEARISH") {
    return "bg-[#F6465D]/15 text-[#F6465D] border-[#F6465D]/40";
  }
  if (bias === "MIXED" || bias === "NEUTRAL" || bias === "RANGING") {
    return "bg-[#D4AF37]/15 text-[#D4AF37] border-[#D4AF37]/40";
  }
  return "bg-[#151A23] text-[#A0A7B4] border-[#252E3F]";
}

function regimeColor(regime: string): string {
  const r = regime.toUpperCase();
  if (r.includes("BULL") || r.includes("UP")) return "bg-[#00C087]";
  if (r.includes("BEAR") || r.includes("DOWN")) return "bg-[#F6465D]";
  if (r.includes("VOL") || r.includes("BREAKOUT")) return "bg-[#D4AF37]";
  return "bg-[#3B82F6]";
}

export function TechnicalAnalysisPage({
  dataStatus,
  gatewayBaseUrl,
  analysisUpdatedSeq,
  onJumpToTimestamp,
  onOpenSettings,
}: TechnicalAnalysisPageProps) {
  const [selectedTf, setSelectedTf] = useState<Timeframe>("15min");
  const [impactFilter, setImpactFilter] = useState<"" | EconomicEventImpact>("");
  const [loading, setLoading] = useState<boolean>(true);
  const [mlStatus, setMlStatus] = useState<ServiceReadiness>("NOT_CONFIGURED");
  const [mlError, setMlError] = useState<string | null>(null);

  const [mtf, setMtf] = useState<MtfAnalysisPayload | null>(null);
  const [indicators, setIndicators] = useState<IndicatorsLatestPayload | null>(
    null
  );
  const [structure, setStructure] = useState<StructurePayload | null>(null);
  const [patterns, setPatterns] = useState<PatternsPayload | null>(null);
  const [levels, setLevels] = useState<LevelsPayload | null>(null);
  const [regime, setRegime] = useState<RegimeSeriesPayload | null>(null);

  const [macro, setMacro] = useState<MacroContextPayload | null>(null);
  const [calendar, setCalendar] = useState<EconomicCalendarPayload | null>(null);
  const [ctxStatus, setCtxStatus] = useState<ContextStatusPayload | null>(null);

  const fetchAll = useCallback(async () => {
    setLoading(true);
    apiClient.setBaseUrl(gatewayBaseUrl);

    const [
      mtfRes,
      indRes,
      structRes,
      patRes,
      lvlRes,
      regRes,
      macroRes,
      calRes,
      statusRes,
    ] = await Promise.all([
      apiClient.getMtfAnalysis(),
      apiClient.getIndicatorsLatest(selectedTf),
      apiClient.getStructure({ timeframe: selectedTf }),
      apiClient.getPatterns({ timeframe: selectedTf }),
      apiClient.getLevels(selectedTf),
      apiClient.getRegimeSeries({ timeframe: selectedTf }),
      apiClient.getMacroContext(),
      apiClient.getEconomicCalendar({
        impact: impactFilter || undefined,
      }),
      apiClient.getContextStatus(),
    ]);

    const indCheck = classifyMl(indRes);
    const mtfCheck = classifyMl(mtfRes);

    setMtf(mtfRes.envelope?.ok ? mtfRes.envelope.data : null);
    setIndicators(indRes.envelope?.ok ? indRes.envelope.data : null);
    setStructure(structRes.envelope?.ok ? structRes.envelope.data : null);
    setPatterns(patRes.envelope?.ok ? patRes.envelope.data : null);
    setLevels(lvlRes.envelope?.ok ? lvlRes.envelope.data : null);
    setRegime(regRes.envelope?.ok ? regRes.envelope.data : null);

    if (indCheck.status === "OK" || mtfCheck.status === "OK") {
      setMlStatus("OK");
      setMlError(null);
    } else {
      setMlStatus(indCheck.status);
      setMlError(indCheck.message ?? mtfCheck.message);
    }

    if (macroRes.envelope?.ok) setMacro(macroRes.envelope.data);
    if (calRes.envelope?.ok) setCalendar(calRes.envelope.data);
    if (statusRes.envelope?.ok) setCtxStatus(statusRes.envelope.data);

    setLoading(false);
  }, [gatewayBaseUrl, selectedTf, impactFilter]);

  useEffect(() => {
    void fetchAll();
  }, [fetchAll, analysisUpdatedSeq]);

  const indicatorRows = useMemo<IndicatorRuleEvaluation[]>(() => {
    if (!indicators) return [];
    const spotPrice = readNumeric(indicators.values, ["close", "price"]);
    return evaluateIndicatorTable(
      indicators.values,
      indicators.volume_type,
      spotPrice
    );
  }, [indicators]);

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-xl font-semibold tracking-tight text-white">
            Technical Analysis &amp; Macro Context
          </h1>
          <p className="text-sm text-[#A0A7B4] max-w-3xl">
            4-timeframe XAU/USD institutional matrix, deterministic indicator
            tables, market structure &amp; S/R zones, FRED real yields &amp;
            Broad USD, and Finnhub macro calendar.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="px-2.5 py-1 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[11px] text-[#A0A7B4]">
            Feed: <strong className="text-white">{dataStatus}</strong>
          </span>
          <button
            type="button"
            onClick={() => void fetchAll()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] disabled:opacity-60 font-mono text-xs font-semibold cursor-pointer"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* ML Service Offline / Not Configured Banner */}
      {mlStatus !== "OK" && !loading ? (
        <div
          role="status"
          className="rounded-lg border border-[#D4AF37]/40 bg-[#D4AF37]/10 px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle
              className="w-4 h-4 text-[#D4AF37] mt-0.5 shrink-0"
              aria-hidden="true"
            />
            <div>
              <div className="text-xs font-semibold text-white">
                ML Analysis Engine:{" "}
                <span className="font-mono text-[#D4AF37]">{mlStatus}</span>
              </div>
              <p className="text-xs text-[#A0A7B4] mt-0.5">
                {mlError ??
                  "Configure ML_SERVICE_URL and ML_SERVICE_TOKEN on the gateway to stream computed indicators, swings, patterns, and 4-TF alignment from the Python ml-service."}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="px-3.5 py-1.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-white hover:border-[#D4AF37]/60 whitespace-nowrap shrink-0 cursor-pointer"
          >
            Check Configuration
          </button>
        </div>
      ) : null}

      {/* 1. 4-Timeframe Institutional Matrix (15m | 1H | 4H | 1D Daily) */}
      <section
        aria-labelledby="mtf-matrix-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#252E3F] pb-3.5">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-[#D4AF37]" aria-hidden="true" />
            <h2
              id="mtf-matrix-heading"
              className="text-sm font-semibold text-white"
            >
              4-Timeframe Institutional Matrix
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`px-2.5 py-1 rounded border font-mono text-xs font-semibold ${biasBadgeClass(
                mtf?.overall_alignment ?? "UNKNOWN"
              )}`}
            >
              {mtf ? mtf.overall_alignment.replace("_", " ") : mlStatus}
            </span>
            {mtf && mtf.daily_bias !== "UNKNOWN" ? (
              <span className="px-2.5 py-1 rounded bg-[#151A23] border border-[#252E3F] font-mono text-xs text-[#A0A7B4]">
                1D Daily Bias:{" "}
                <strong className="text-white">{mtf.daily_bias}</strong>
              </span>
            ) : null}
          </div>
        </div>

        {mtf?.countertrend_alert ? (
          <div
            role="alert"
            className="px-4 py-2.5 rounded-md bg-[#D4AF37]/15 border border-[#D4AF37]/45 text-xs text-[#D4AF37] flex items-center gap-2"
          >
            <AlertTriangle className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>
              <strong>Countertrend Alert:</strong>{" "}
              {mtf.countertrend_message ??
                "Intraday 15m/1H direction diverges from higher-timeframe 4H/1D structure."}
            </span>
          </div>
        ) : null}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {TF_TABS.map((tf) => {
            const entry = mtf?.timeframes.find((t) => t.timeframe === tf.id);
            const score = entry?.trend_score ?? null;
            const scorePct =
              score !== null
                ? Math.min(100, Math.max(8, Math.round(Math.abs(score) * 100)))
                : 0;
            const barColor =
              entry?.bias === "BULLISH"
                ? "bg-[#00C087]"
                : entry?.bias === "BEARISH"
                  ? "bg-[#F6465D]"
                  : "bg-[#D4AF37]";

            return (
              <div
                key={tf.id}
                className="p-4 rounded-md bg-[#151A23] border border-[#252E3F] space-y-2.5"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-sm font-semibold text-white">
                    {tf.label}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded border font-mono text-[10px] font-semibold ${biasBadgeClass(
                      entry?.bias ?? "UNKNOWN"
                    )}`}
                  >
                    {entry ? entry.bias : "UNAVAILABLE"}
                  </span>
                </div>

                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono text-[#A0A7B4] tabular-nums">
                    <span>Trend Score</span>
                    <span className="text-white">
                      {score !== null
                        ? `${score >= 0 ? "+" : ""}${score.toFixed(2)}`
                        : "—"}
                    </span>
                  </div>
                  <div className="h-1.5 w-full rounded bg-[#0B0E14] border border-[#252E3F] overflow-hidden">
                    {score !== null ? (
                      <div
                        className={`h-full ${barColor}`}
                        style={{ width: `${scorePct}%` }}
                      />
                    ) : null}
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-1 text-[11px] font-mono tabular-nums">
                  <div>
                    <span className="text-[#A0A7B4]">RSI 14: </span>
                    <span className="text-white">
                      {entry?.rsi_14 !== null && entry?.rsi_14 !== undefined
                        ? entry.rsi_14.toFixed(1)
                        : "—"}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#A0A7B4]">ADX 14: </span>
                    <span className="text-white">
                      {entry?.adx_14 !== null && entry?.adx_14 !== undefined
                        ? entry.adx_14.toFixed(1)
                        : "—"}
                    </span>
                  </div>
                  <div className="col-span-2 truncate text-[#A0A7B4]">
                    EMA:{" "}
                    <span className="text-white">
                      {entry?.ema_alignment ?? "—"}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Timeframe Selector Shared by Indicator Tables, Structure & Levels */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div
          role="tablist"
          aria-label="Analysis timeframe selector"
          className="inline-flex items-center rounded-md bg-[#151A23] border border-[#252E3F] p-1"
        >
          {TF_TABS.map((tf) => {
            const active = selectedTf === tf.id;
            return (
              <button
                key={tf.id}
                role="tab"
                aria-selected={active}
                type="button"
                onClick={() => setSelectedTf(tf.id)}
                className={`px-3.5 py-1.5 rounded text-xs font-mono font-medium transition-colors cursor-pointer ${
                  active
                    ? "bg-[#D4AF37] text-[#0B0E14]"
                    : "text-[#A0A7B4] hover:text-white"
                }`}
              >
                {tf.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2 text-xs font-mono text-[#A0A7B4]">
          {indicators?.volume_type === "tick" ? (
            <span className="px-2.5 py-1 rounded bg-[#00C087]/10 border border-[#00C087]/35 text-[#00C087]">
              OANDA Tick Volume
            </span>
          ) : (
            <span className="px-2.5 py-1 rounded bg-[#151A23] border border-[#252E3F] text-[#A0A7B4]">
              Tick Volume Disabled (volume_type=none)
            </span>
          )}
        </div>
      </div>

      {/* 2. Indicator Tables (Trend, Momentum, Volatility, Tick Volume) */}
      <section
        aria-labelledby="indicators-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg overflow-hidden"
      >
        <div className="px-5 py-3.5 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-[#D4AF37]" aria-hidden="true" />
            <h2
              id="indicators-heading"
              className="text-sm font-semibold text-white"
            >
              Deterministic Indicator Tables ({selectedTf})
            </h2>
          </div>
          <span className="font-mono text-[11px] text-[#A0A7B4] tabular-nums">
            As of: {indicators?.as_of_candle ?? "—"}
          </span>
        </div>

        {!indicators ? (
          <div className="p-6 text-xs text-[#A0A7B4]">
            No computed indicators available for {selectedTf} ({mlStatus}).
            AURUM never simulates indicator values.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-[#252E3F]">
            {CATEGORIES.map((cat) => {
              const rows = indicatorRows.filter((r) => r.category === cat.id);
              const isVolumeDisabled =
                cat.id === "volume" && indicators.volume_type === "none";

              return (
                <div
                  key={cat.id}
                  className="p-4 border-b border-[#252E3F] space-y-3"
                >
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-[#D4AF37]">
                      {cat.title}
                    </h3>
                    {cat.id === "volume" ? (
                      <span className="font-mono text-[10px] px-2 py-0.5 rounded bg-[#151A23] border border-[#252E3F] text-[#A0A7B4]">
                        {indicators.volume_type === "tick"
                          ? "OANDA Tick Volume"
                          : "Disabled"}
                      </span>
                    ) : null}
                  </div>

                  {isVolumeDisabled ? (
                    <div className="p-3 rounded bg-[#151A23] border border-[#252E3F] text-xs text-[#A0A7B4]">
                      Tick volume indicators are disabled because{" "}
                      <span className="font-mono text-white">
                        volume_type = &quot;none&quot;
                      </span>{" "}
                      on the active candle source. Switch to OANDA for tick
                      volume.
                    </div>
                  ) : (
                    <div className="divide-y divide-[#252E3F]">
                      {rows.map((row) => (
                        <div
                          key={row.key}
                          className="py-2.5 flex items-start justify-between gap-3 text-xs"
                        >
                          <div className="min-w-0">
                            <div className="font-medium text-white">
                              {row.label}
                            </div>
                            <p className="text-[11px] text-[#A0A7B4] mt-0.5 leading-snug">
                              {row.ruleText}
                            </p>
                          </div>
                          <div className="text-right shrink-0 space-y-1">
                            <div className="font-mono font-semibold text-white tabular-nums">
                              {row.formattedValue}
                            </div>
                            <span
                              className={`inline-block px-1.5 py-0.5 rounded border font-mono text-[10px] ${biasBadgeClass(
                                row.tone
                              )}`}
                            >
                              {row.tone}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* 3. Market Structure, Swings, Candlestick Patterns, S/R & Zones, Regime Strip */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Swings & BOS/CHoCH + Candlestick Patterns */}
        <section className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-[#252E3F] pb-3">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#D4AF37]" aria-hidden="true" />
              <span>Swings, BOS/CHoCH &amp; Patterns ({selectedTf})</span>
            </h2>
            <span
              className={`px-2 py-0.5 rounded border font-mono text-[10px] font-semibold ${biasBadgeClass(
                structure?.trend ?? "UNKNOWN"
              )}`}
            >
              {structure?.trend ?? mlStatus}
            </span>
          </div>

          {/* Swings & Structure Breaks */}
          <div className="space-y-2">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#A0A7B4]">
              Recent Swings &amp; Structure Breaks
            </div>
            {!structure ||
            (structure.swings.length === 0 && structure.breaks.length === 0) ? (
              <div className="p-3 rounded bg-[#151A23] border border-[#252E3F] text-xs text-[#A0A7B4]">
                No swing points or BOS/CHoCH events available for {selectedTf}.
              </div>
            ) : (
              <div className="space-y-2">
                {structure.breaks.slice(-4).reverse().map((br, idx) => (
                  <div
                    key={`${br.timestamp}-${idx}`}
                    className="px-3 py-2 rounded bg-[#151A23] border border-[#252E3F] flex items-center justify-between text-xs font-mono tabular-nums"
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className={`px-1.5 py-0.5 rounded border text-[10px] ${biasBadgeClass(
                          br.direction
                        )}`}
                      >
                        {br.kind} {br.direction}
                      </span>
                      <span className="text-white">${br.level.toFixed(2)}</span>
                    </div>
                    <span className="text-[11px] text-[#A0A7B4]">
                      {br.timestamp.replace("T", " ").slice(0, 16)} UTC
                    </span>
                  </div>
                ))}

                <div className="flex flex-wrap gap-1.5 pt-1">
                  {structure.swings.slice(-8).map((sw, idx) => (
                    <span
                      key={`${sw.timestamp}-${idx}`}
                      className="px-2 py-1 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[11px] tabular-nums text-[#A0A7B4]"
                    >
                      <strong className="text-white">{sw.kind}</strong> $
                      {sw.price.toFixed(2)}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Candlestick Patterns (Click jumps chart to timestamp) */}
          <div className="space-y-2 pt-2 border-t border-[#252E3F]">
            <div className="text-[11px] font-medium uppercase tracking-wider text-[#A0A7B4]">
              Candlestick Patterns (click to inspect on Dashboard chart)
            </div>
            {!patterns || patterns.patterns.length === 0 ? (
              <div className="p-3 rounded bg-[#151A23] border border-[#252E3F] text-xs text-[#A0A7B4]">
                No candlestick patterns detected for {selectedTf}.
              </div>
            ) : (
              <div className="divide-y divide-[#252E3F] border border-[#252E3F] rounded bg-[#151A23]">
                {patterns.patterns.slice(0, 8).map((pt, idx) => (
                  <button
                    key={`${pt.timestamp}-${pt.pattern}-${idx}`}
                    type="button"
                    onClick={() => onJumpToTimestamp(pt.timestamp)}
                    className="w-full px-3 py-2 flex items-center justify-between gap-2 text-xs hover:bg-[#1B2230] transition-colors text-left cursor-pointer"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`px-1.5 py-0.5 rounded border font-mono text-[10px] shrink-0 ${biasBadgeClass(
                          pt.direction
                        )}`}
                      >
                        {pt.direction}
                      </span>
                      <span className="font-medium text-white truncate">
                        {pt.pattern}
                      </span>
                    </div>
                    <div className="flex items-center gap-2 font-mono text-[11px] text-[#A0A7B4] tabular-nums shrink-0">
                      <span>
                        {pt.timestamp.replace("T", " ").slice(5, 16)} UTC
                      </span>
                      <ArrowUpRight
                        className="w-3.5 h-3.5 text-[#D4AF37]"
                        aria-hidden="true"
                      />
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* S/R, PDH/PDL, Supply/Demand Zones & Regime Timeline Strip */}
        <section className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-[#252E3F] pb-3">
            <h2 className="text-sm font-semibold text-white">
              Support/Resistance, PDH/PDL &amp; Zones ({selectedTf})
            </h2>
            <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
              <span className="text-[#A0A7B4]">
                PDH{" "}
                <strong className="text-[#00C087]">
                  {levels?.pdh !== null && levels?.pdh !== undefined
                    ? `$${levels.pdh.toFixed(2)}`
                    : "—"}
                </strong>
              </span>
              <span className="text-[#252E3F]">·</span>
              <span className="text-[#A0A7B4]">
                PDL{" "}
                <strong className="text-[#F6465D]">
                  {levels?.pdl !== null && levels?.pdl !== undefined
                    ? `$${levels.pdl.toFixed(2)}`
                    : "—"}
                </strong>
              </span>
            </div>
          </div>

          {!levels ||
          (levels.levels.length === 0 && levels.zones.length === 0) ? (
            <div className="p-3 rounded bg-[#151A23] border border-[#252E3F] text-xs text-[#A0A7B4]">
              No S/R levels or supply/demand zones returned for {selectedTf}.
            </div>
          ) : (
            <div className="overflow-x-auto border border-[#252E3F] rounded bg-[#151A23]">
              <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                <thead>
                  <tr className="border-b border-[#252E3F] bg-[#0B0E14] text-[10px] text-[#A0A7B4]">
                    <th className="py-2 px-3">Type</th>
                    <th className="py-2 px-3">Price / Range</th>
                    <th className="py-2 px-3 text-right">Touches / State</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#252E3F]">
                  {levels.levels.slice(0, 6).map((lv, idx) => (
                    <tr key={`lv-${idx}`}>
                      <td className="py-2 px-3 text-white">{lv.kind}</td>
                      <td className="py-2 px-3 text-white">
                        ${lv.price.toFixed(2)}
                      </td>
                      <td className="py-2 px-3 text-right text-[#A0A7B4]">
                        {lv.touches !== null && lv.touches !== undefined
                          ? `${lv.touches} touches`
                          : "—"}
                      </td>
                    </tr>
                  ))}
                  {levels.zones.slice(0, 4).map((z, idx) => (
                    <tr key={`zn-${idx}`}>
                      <td
                        className={`py-2 px-3 ${
                          z.kind === "DEMAND"
                            ? "text-[#00C087]"
                            : "text-[#F6465D]"
                        }`}
                      >
                        {z.kind} ZONE
                      </td>
                      <td className="py-2 px-3 text-white">
                        ${z.low.toFixed(2)} – ${z.high.toFixed(2)}
                      </td>
                      <td className="py-2 px-3 text-right text-[#A0A7B4]">
                        {z.mitigated ? "Mitigated" : "Fresh"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* Market Regime Timeline Strip */}
          <div className="space-y-2 pt-2 border-t border-[#252E3F]">
            <div className="flex items-center justify-between text-xs">
              <span className="text-[11px] font-medium uppercase tracking-wider text-[#A0A7B4]">
                Market Regime Timeline Strip
              </span>
              <span className="font-mono text-xs text-white uppercase">
                {regime?.current_regime
                  ? regime.current_regime.replace(/_/g, " ")
                  : mlStatus}
              </span>
            </div>

            {!regime || regime.series.length === 0 ? (
              <div className="p-3 rounded bg-[#151A23] border border-[#252E3F] text-xs text-[#A0A7B4]">
                No regime history returned for {selectedTf}.
              </div>
            ) : (
              <div className="space-y-1.5">
                <div
                  className="flex h-4 w-full rounded overflow-hidden border border-[#252E3F] bg-[#0B0E14]"
                  aria-label="Market regime timeline"
                >
                  {regime.series.slice(-48).map((pt, idx) => (
                    <div
                      key={`${pt.timestamp}-${idx}`}
                      title={`${pt.timestamp.replace("T", " ").slice(0, 16)} UTC — ${pt.regime}`}
                      className={`flex-1 ${regimeColor(pt.regime)} opacity-85 hover:opacity-100 transition-opacity`}
                    />
                  ))}
                </div>
                <div className="flex items-center justify-between text-[10px] font-mono text-[#A0A7B4] tabular-nums">
                  <span>
                    {regime.series[0]?.timestamp.slice(0, 16).replace("T", " ")}
                  </span>
                  <span>
                    {regime.series[regime.series.length - 1]?.timestamp
                      .slice(0, 16)
                      .replace("T", " ")}{" "}
                    UTC
                  </span>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* 4. Macro Context (FRED 60-Day Sparklines) & Economic Calendar (Finnhub) */}
      <section
        aria-labelledby="macro-context-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#252E3F] pb-3.5">
          <div>
            <h2
              id="macro-context-heading"
              className="text-sm font-semibold text-white flex items-center gap-2"
            >
              <Globe className="w-4 h-4 text-[#D4AF37]" aria-hidden="true" />
              <span>FRED Macro Drivers (60-Day Sparklines)</span>
            </h2>
            <p className="text-xs text-[#A0A7B4] mt-0.5">
              Daily real yields, Treasury rates, inflation breakevens, and
              Trade-Weighted Broad USD (DTWEXBGS — daily Fed index, not intraday
              DXY).
            </p>
          </div>
          <span className="px-2.5 py-1 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[11px] text-[#A0A7B4]">
            FRED:{" "}
            <strong
              className={
                ctxStatus?.fred.status === "OK"
                  ? "text-[#00C087]"
                  : "text-[#D4AF37]"
              }
            >
              {ctxStatus?.fred.status ?? "NOT_CONFIGURED"}
            </strong>
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          {(macro?.series ?? []).map((series) => {
            const chartData = series.history;
            const deltaColor =
              series.daily_change === null
                ? "text-[#A0A7B4]"
                : series.daily_change > 0
                  ? "text-[#F6465D]"
                  : series.daily_change < 0
                    ? "text-[#00C087]"
                    : "text-[#A0A7B4]";

            return (
              <div
                key={series.series_id}
                className="p-4 rounded-md bg-[#151A23] border border-[#252E3F] flex flex-col justify-between gap-3"
              >
                <div className="space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-[#D4AF37]">
                      {series.series_id}
                    </span>
                    <span className="font-mono text-[10px] text-[#A0A7B4]">
                      {series.latest_date ?? "No data"}
                    </span>
                  </div>
                  <div className="text-xs font-medium text-white leading-snug">
                    {series.label}
                  </div>
                  <div className="flex items-baseline gap-2 font-mono tabular-nums pt-0.5">
                    <span className="text-lg font-semibold text-white">
                      {series.latest_value !== null
                        ? `${series.latest_value.toFixed(2)}${series.unit === "%" ? "%" : ""}`
                        : "—"}
                    </span>
                    {series.daily_change !== null ? (
                      <span className={`text-[11px] ${deltaColor}`}>
                        1D {series.daily_change >= 0 ? "+" : ""}
                        {series.daily_change.toFixed(2)}
                      </span>
                    ) : null}
                  </div>
                </div>

                {/* 60-Day Recharts Sparkline */}
                <div className="h-[64px] w-full">
                  {chartData.length >= 2 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={chartData}>
                        <YAxis hide domain={["auto", "auto"]} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0B0E14",
                            border: "1px solid #252E3F",
                            fontSize: "11px",
                            fontFamily: "JetBrains Mono, monospace",
                          }}
                          labelStyle={{ color: "#A0A7B4" }}
                        />
                        <Area
                          type="monotone"
                          dataKey="value"
                          stroke="#D4AF37"
                          strokeWidth={1.5}
                          fill="#D4AF37"
                          fillOpacity={0.14}
                          isAnimationActive={false}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="h-full rounded bg-[#0B0E14] border border-[#252E3F] flex items-center justify-center text-[10px] font-mono text-[#A0A7B4]">
                      {ctxStatus?.fred.status === "NOT_CONFIGURED"
                        ? "Configure FRED_API_KEY"
                        : "Awaiting observations"}
                    </div>
                  )}
                </div>

                <div className="text-[10px] text-[#A0A7B4] leading-snug border-t border-[#252E3F] pt-2">
                  {series.subtitle}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Economic Calendar Table (Finnhub) */}
      <section
        aria-labelledby="economic-calendar-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg overflow-hidden"
      >
        <div className="px-5 py-3.5 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2
              id="economic-calendar-heading"
              className="text-sm font-semibold text-white flex items-center gap-2"
            >
              <Calendar className="w-4 h-4 text-[#D4AF37]" aria-hidden="true" />
              <span>Upcoming High-Impact Economic Events (Finnhub)</span>
            </h2>
            <p className="text-xs text-[#A0A7B4] mt-0.5">
              US &amp; G7 Gold drivers (FOMC, CPI, PCE, NFP, Claims, GDP, ISM,
              Retail Sales).
            </p>
          </div>

          <div className="flex items-center gap-2">
            <span className="px-2.5 py-1 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[11px] text-[#A0A7B4]">
              Finnhub:{" "}
              <strong
                className={
                  ctxStatus?.finnhub.status === "OK"
                    ? "text-[#00C087]"
                    : "text-[#D4AF37]"
                }
              >
                {ctxStatus?.finnhub.status ?? "NOT_CONFIGURED"}
              </strong>
            </span>
            <select
              aria-label="Filter calendar by impact"
              value={impactFilter}
              onChange={(e) =>
                setImpactFilter(e.target.value as "" | EconomicEventImpact)
              }
              className="h-8 px-2.5 rounded-md bg-[#0B0E14] border border-[#252E3F] text-xs font-mono text-white focus:outline-none focus:border-[#D4AF37]"
            >
              <option value="">All Impacts</option>
              <option value="high">High Impact</option>
              <option value="medium">Medium Impact</option>
              <option value="low">Low Impact</option>
            </select>
          </div>
        </div>

        {ctxStatus?.finnhub.status === "UNAVAILABLE" &&
        ctxStatus.finnhub.error ? (
          <div className="px-5 py-3 bg-[#D4AF37]/10 border-b border-[#D4AF37]/30 text-xs font-mono text-[#D4AF37]">
            {ctxStatus.finnhub.error}
          </div>
        ) : null}

        {!calendar || calendar.events.length === 0 ? (
          <div className="p-6 text-xs text-[#A0A7B4]">
            {ctxStatus?.finnhub.status === "NOT_CONFIGURED"
              ? "Configure FINNHUB_API_KEY on the gateway to ingest real US & G7 macro release schedules."
              : ctxStatus?.finnhub.error
                ? ctxStatus.finnhub.error
                : "No scheduled economic events matching this filter."}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-[#252E3F] bg-[#151A23]/60 text-[11px] font-medium text-[#A0A7B4]">
                  <th className="py-2.5 px-5">Scheduled (UTC)</th>
                  <th className="py-2.5 px-3">Country</th>
                  <th className="py-2.5 px-3">Category</th>
                  <th className="py-2.5 px-3">Event</th>
                  <th className="py-2.5 px-3">Impact</th>
                  <th className="py-2.5 px-3 text-right">Forecast</th>
                  <th className="py-2.5 px-3 text-right">Previous</th>
                  <th className="py-2.5 px-5 text-right">Actual</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#252E3F] font-mono tabular-nums">
                {calendar.events.map((ev, idx) => (
                  <tr
                    key={`${ev.scheduled_at}-${ev.event}-${idx}`}
                    className="hover:bg-[#151A23]/40"
                  >
                    <td className="py-2.5 px-5 text-[#A0A7B4] whitespace-nowrap">
                      {ev.scheduled_at.replace("T", " ").slice(0, 16)}
                    </td>
                    <td className="py-2.5 px-3 text-white">{ev.country}</td>
                    <td className="py-2.5 px-3 text-[#D4AF37]">
                      {ev.category}
                    </td>
                    <td className="py-2.5 px-3 font-sans text-white">
                      {ev.event}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`px-1.5 py-0.5 rounded border text-[10px] uppercase ${
                          ev.impact === "high"
                            ? "bg-[#F6465D]/15 text-[#F6465D] border-[#F6465D]/40"
                            : ev.impact === "medium"
                              ? "bg-[#D4AF37]/15 text-[#D4AF37] border-[#D4AF37]/40"
                              : "bg-[#151A23] text-[#A0A7B4] border-[#252E3F]"
                        }`}
                      >
                        {ev.impact}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right text-[#A0A7B4]">
                      {ev.forecast !== null ? ev.forecast : "—"}
                    </td>
                    <td className="py-2.5 px-3 text-right text-[#A0A7B4]">
                      {ev.previous !== null ? ev.previous : "—"}
                    </td>
                    <td className="py-2.5 px-5 text-right text-white">
                      {ev.actual !== null ? ev.actual : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
