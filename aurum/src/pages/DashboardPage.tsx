import { useState } from "react";
import { AlertTriangle, Info, Radio } from "lucide-react";
import type { DataStatus, Horizon, Timeframe } from "../../shared/contracts.ts";
import { AnalysisSidebar } from "../components/AnalysisSidebar.tsx";
import { CandlestickChart } from "../components/CandlestickChart.tsx";
import { DemoAutoTradeBar } from "../components/DemoAutoTradeBar.tsx";
import { HistoricalDataTable } from "../components/HistoricalDataTable.tsx";
import { SystemHealthCard } from "../components/SystemHealthCard.tsx";
import { useAnalysisContext } from "../hooks/useAnalysisContext.ts";
import type { GatewayState } from "../hooks/useGatewayHealth.ts";
import { useLivePrediction } from "../hooks/useLivePrediction.ts";
import type { MarketStreamState } from "../hooks/useMarketStream.ts";

interface DashboardPageProps {
  gateway: GatewayState;
  stream: MarketStreamState;
  gatewayBaseUrl: string;
  focusTimestamp?: string | null;
  onOpenSettings: () => void;
}

function StatusBanner({
  dataStatus,
  nextOpenIso,
  onOpenSettings,
}: {
  dataStatus: DataStatus;
  nextOpenIso: string | null;
  onOpenSettings: () => void;
}) {
  if (dataStatus === "LIVE" || dataStatus === "DELAYED") {
    return null;
  }

  const config: Record<
    Exclude<DataStatus, "LIVE" | "DELAYED">,
    {
      title: string;
      message: string;
      tone: "gold" | "red" | "neutral";
      showSettingsCta: boolean;
    }
  > = {
    NOT_CONFIGURED: {
      title: "Market Data Provider Not Configured",
      message:
        "Add OANDA_API_TOKEN + OANDA_ACCOUNT_ID (primary) or TWELVE_DATA_API_KEY (fallback) in server Secrets to stream live XAU/USD data. AURUM never simulates prices.",
      tone: "gold",
      showSettingsCta: true,
    },
    STALE: {
      title: "Market Feed Stale",
      message:
        "Latest XAU/USD quote has exceeded the configured freshness threshold. Check provider health or trigger a manual poll in Settings.",
      tone: "gold",
      showSettingsCta: true,
    },
    UNAVAILABLE: {
      title: "Market Data Temporarily Unavailable",
      message:
        "Gateway cannot currently reach upstream pricing or has not yet completed its first poll. Live stream will resync automatically when restored.",
      tone: "red",
      showSettingsCta: true,
    },
    MARKET_CLOSED: {
      title: "XAU/USD Market Closed",
      message: nextOpenIso
        ? `Spot gold trading is closed (weekend / NY 17:00 rollover break). Next scheduled open: ${nextOpenIso.replace("T", " ").slice(0, 16)} UTC.`
        : "Spot gold trading is currently closed (Friday 17:00 – Sunday 17:00 America/New_York or daily 17:00–18:00 NY maintenance).",
      tone: "neutral",
      showSettingsCta: false,
    },
  };

  const b = config[dataStatus];
  const containerStyles =
    b.tone === "red"
      ? "bg-[#F43F5E]/10 border-[#F43F5E]/30 text-[#F43F5E]"
      : b.tone === "gold"
        ? "bg-[#F59E0B]/10 border-[#F59E0B]/30 text-[#F59E0B]"
        : "bg-[#111622] border-white/[0.06] text-[#94A3B8]";

  return (
    <div
      role="status"
      className={`rounded-2xl border px-5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${containerStyles}`}
    >
      <div className="flex items-start gap-3 min-w-0">
        {b.tone === "neutral" ? (
          <Info className="w-4 h-4 mt-0.5 shrink-0" aria-hidden="true" />
        ) : (
          <AlertTriangle
            className="w-4 h-4 mt-0.5 shrink-0"
            aria-hidden="true"
          />
        )}
        <div className="min-w-0">
          <div className="text-xs font-semibold text-white">{b.title}</div>
          <p className="text-xs text-[#A0A7B4] mt-0.5 leading-relaxed">
            {b.message}
          </p>
        </div>
      </div>

      {b.showSettingsCta ? (
        <button
          type="button"
          onClick={onOpenSettings}
          className="px-3.5 py-1.5 rounded-md text-xs font-medium bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          Market Data Operations
        </button>
      ) : null}
    </div>
  );
}

export function DashboardPage({
  gateway,
  stream,
  gatewayBaseUrl,
  focusTimestamp = null,
  onOpenSettings,
}: DashboardPageProps) {
  const [chartTimeframe, setChartTimeframe] = useState<Timeframe>("15min");
  const [horizon, setHorizon] = useState<Horizon>("15min");

  const effectivePrice = stream.price ?? gateway.marketPrice;
  const effectiveStatus = stream.status ?? gateway.marketStatus;
  const effectiveDataStatus = stream.status
    ? stream.dataStatus
    : gateway.dataStatus;

  const analysis = useAnalysisContext({
    baseUrl: gatewayBaseUrl,
    horizon,
    chartTimeframe,
    analysisUpdatedSeq: stream.analysisUpdatedSeq,
  });

  const livePred = useLivePrediction({
    baseUrl: gatewayBaseUrl,
    horizon,
    closedCandleSeq: stream.closedCandleSeq,
  });

  const handleRescan = () => {
    void Promise.all([
      stream.forceResync(),
      gateway.refresh(),
      analysis.rescan(),
      livePred.refresh(),
    ]);
  };

  const sessions =
    effectivePrice?.sessions.active_sessions ??
    effectiveStatus?.sessions.active_sessions ??
    [];
  const wsDotColor =
    stream.connectionState === "CONNECTED"
      ? "bg-[#10B981]"
      : stream.connectionState === "POLLING_FALLBACK"
        ? "bg-[#F59E0B]"
        : "bg-[#F43F5E]";

  return (
    <div className="space-y-5">
      {/* Status Banner (STALE / UNAVAILABLE / NOT_CONFIGURED / MARKET_CLOSED) */}
      <StatusBanner
        dataStatus={effectiveDataStatus}
        nextOpenIso={effectiveStatus?.next_open ?? null}
        onOpenSettings={onOpenSettings}
      />

      {/* OANDA Practice (Demo) Auto-Execution Control Strip */}
      <DemoAutoTradeBar gatewayBaseUrl={gatewayBaseUrl} />

      {/* 2-Column Institutional Terminal Layout (~68% Left Chart/Ledger + ~32% Sticky Right Analysis Sidebar) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        {/* Left Main Column */}
        <div className="xl:col-span-8 min-w-0 space-y-5">
          {/* Compact Feed & Session Strip */}
          <div className="bg-[#111622] border border-white/[0.06] rounded-2xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
            <div className="flex flex-wrap items-center gap-3">
              <span className="inline-flex items-center gap-1.5 text-[#94A3B8]">
                <span
                  className={`w-2 h-2 rounded-full ${wsDotColor}`}
                  aria-hidden="true"
                />
                <span>WS {stream.connectionState}</span>
              </span>
              <span className="text-white/10">|</span>
              <span className="text-[#94A3B8]">
                Sessions:{" "}
                <strong className="text-white font-medium">
                  {sessions.length > 0 ? sessions.join(" · ") : "Off-Session"}
                </strong>
              </span>
              <span className="text-white/10 hidden sm:inline">|</span>
              <span className="hidden sm:inline-flex items-center gap-1 text-[#94A3B8]">
                <Radio className="w-3 h-3 text-[#10B981]" aria-hidden="true" />
                <span>
                  15m bars:{" "}
                  <strong className="text-white tabular-nums">
                    {(effectiveStatus?.candles_15m.count ?? 0).toLocaleString()}
                  </strong>
                </span>
              </span>
            </div>

            <div className="flex items-center gap-2 text-[11px] text-[#94A3B8]">
              <span>
                ML Engine:{" "}
                <strong
                  className={
                    analysis.mlStatus === "OK"
                      ? "text-[#10B981]"
                      : "text-[#F59E0B]"
                  }
                >
                  {analysis.mlStatus}
                </strong>
              </span>
            </div>
          </div>

          {/* Primary Clean Uncluttered Chart (Candlesticks + subtle EMA 9 + typed Step 14 forecastOverlay) */}
          <CandlestickChart
            baseUrl={gatewayBaseUrl}
            timeframe={chartTimeframe}
            onTimeframeChange={setChartTimeframe}
            price={effectivePrice}
            dataStatus={effectiveDataStatus}
            formingCandle={effectivePrice?.forming_candle ?? null}
            lastClosedCandle={stream.lastClosedCandle}
            closedCandleSeq={stream.closedCandleSeq}
            resyncCounter={stream.resyncCounter}
            ema9Points={analysis.ema9Series}
            forecastOverlay={livePred.forecastOverlay}
            focusTimestamp={focusTimestamp}
            onRescan={handleRescan}
            rescanning={analysis.rescanning}
            onOpenSettings={onOpenSettings}
          />

          {/* Historical OHLCV Ledger + Compact System Health */}
          <div className="space-y-5">
            <HistoricalDataTable baseUrl={gatewayBaseUrl} />
            <SystemHealthCard
              gateway={gateway}
              gatewayBaseUrl={gatewayBaseUrl}
              onOpenSettings={onOpenSettings}
            />
          </div>
        </div>

        {/* Right Sticky Analysis Sidebar */}
        <div className="xl:col-span-4 min-w-0 xl:sticky xl:top-20">
          <AnalysisSidebar
            horizon={horizon}
            onChangeHorizon={setHorizon}
            forecastOverlay={livePred.forecastOverlay}
            mlStatus={analysis.mlStatus}
            snapshot={analysis.snapshot}
            indicatorsLatest={analysis.indicatorsLatest}
            mtf={analysis.mtf}
            structure={analysis.structure}
            macro={analysis.macro}
            eventRisk={analysis.eventRisk}
            contextStatus={analysis.contextStatus}
            marketOpen={effectiveStatus?.market_open ?? false}
            nextOpenIso={effectiveStatus?.next_open ?? null}
            clockOffsetMs={stream.clockOffsetMs}
            onOpenSettings={onOpenSettings}
          />
        </div>
      </div>
    </div>
  );
}
