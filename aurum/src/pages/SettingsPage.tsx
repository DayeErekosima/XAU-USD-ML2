import { useCallback, useEffect, useState, type FormEvent } from "react";
import {
  ClipboardCheck,
  Database,
  DownloadCloud,
  Eye,
  EyeOff,
  Play,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
  Trash2,
  Wrench,
} from "lucide-react";
import type {
  DataQualityEventItem,
  DataQualityEventType,
  SelfTestPayload,
  SoakReportPayload,
} from "../../shared/contracts.ts";
import type { GatewayState } from "../hooks/useGatewayHealth.ts";
import {
  apiClient,
  clearSessionAdminToken,
  getSessionAdminToken,
  setSessionAdminToken,
  setStoredBaseUrl,
} from "../lib/api.ts";
import {
  DataStatusPill,
  SelfTestStatusText,
} from "../components/StatusIndicator.tsx";

interface SettingsPageProps {
  gateway: GatewayState;
  gatewayBaseUrl: string;
  onChangeGatewayBaseUrl: (nextUrl: string) => void;
}

interface ConfigRow {
  service: string;
  role: string;
  configured: boolean;
  envVars: string;
  instructions: string;
}

const DQ_FILTER_OPTIONS: Array<{ value: "" | DataQualityEventType; label: string }> = [
  { value: "", label: "All Event Types" },
  { value: "MISSING_CANDLE", label: "MISSING_CANDLE" },
  { value: "REJECTED_CANDLE", label: "REJECTED_CANDLE" },
  { value: "REVISION", label: "REVISION" },
  { value: "SUSPECT_MOVE", label: "SUSPECT_MOVE" },
  { value: "STALE_DATA", label: "STALE_DATA" },
  { value: "PROVIDER_ERROR", label: "PROVIDER_ERROR" },
  { value: "PROVIDER_FAILOVER", label: "PROVIDER_FAILOVER" },
];

function formatDateRange(earliest: string | null, latest: string | null): string {
  if (!earliest || !latest) return "No candles stored";
  return `${earliest.slice(0, 10)} → ${latest.slice(0, 10)}`;
}

export function SettingsPage({
  gateway,
  gatewayBaseUrl,
  onChangeGatewayBaseUrl,
}: SettingsPageProps) {
  // Configurable Gateway API Base URL (Desktop / Tauri wrapper readiness)
  const [urlInput, setUrlInput] = useState<string>(gatewayBaseUrl);
  const [urlError, setUrlError] = useState<string | null>(null);
  const [urlSavedMsg, setUrlSavedMsg] = useState<string | null>(null);

  // Admin token held strictly in sessionStorage
  const [adminToken, setAdminToken] = useState<string>(() =>
    getSessionAdminToken()
  );
  const [showToken, setShowToken] = useState<boolean>(false);

  // Market Data Operations state
  const [opBusy, setOpBusy] = useState<"backfill" | "poll" | "gaps" | null>(
    null
  );
  const [opMessage, setOpMessage] = useState<string | null>(null);
  const [opError, setOpError] = useState<string | null>(null);

  // Data Quality Events table
  const [dqTypeFilter, setDqTypeFilter] = useState<"" | DataQualityEventType>(
    ""
  );
  const [dqEvents, setDqEvents] = useState<DataQualityEventItem[]>([]);
  const [dqLoading, setDqLoading] = useState<boolean>(false);
  const [dqError, setDqError] = useState<string | null>(null);

  // Diagnostics self-test state
  const [runningSelfTest, setRunningSelfTest] = useState<boolean>(false);
  const [selfTestResult, setSelfTestResult] = useState<SelfTestPayload | null>(
    null
  );
  const [selfTestError, setSelfTestError] = useState<string | null>(null);

  // Data Integrity & Soak Report state (Step 4)
  const [soakHours, setSoakHours] = useState<number>(48);
  const [soakLoading, setSoakLoading] = useState<boolean>(false);
  const [soakReport, setSoakReport] = useState<SoakReportPayload | null>(null);
  const [soakError, setSoakError] = useState<string | null>(null);

  const loadDataQuality = useCallback(
    async (filterType: "" | DataQualityEventType) => {
      setDqLoading(true);
      setDqError(null);
      apiClient.setBaseUrl(gatewayBaseUrl);
      const res = await apiClient.getDataQualityEvents(
        50,
        filterType || undefined
      );
      if (res.networkError || !res.envelope) {
        setDqError(res.networkError ?? "Failed to load data quality events.");
      } else if (!res.envelope.ok) {
        setDqError(res.envelope.error.message);
      } else {
        setDqEvents(res.envelope.data.events);
      }
      setDqLoading(false);
    },
    [gatewayBaseUrl]
  );

  useEffect(() => {
    void loadDataQuality(dqTypeFilter);
  }, [loadDataQuality, dqTypeFilter]);

  const handleSaveBaseUrl = (e: FormEvent) => {
    e.preventDefault();
    setUrlError(null);
    setUrlSavedMsg(null);

    const saved = setStoredBaseUrl(urlInput);
    if (!saved.valid) {
      setUrlError(saved.error ?? "Invalid Gateway URL.");
      return;
    }

    setUrlInput(saved.normalized);
    onChangeGatewayBaseUrl(saved.normalized);
    setUrlSavedMsg(
      saved.normalized
        ? `Gateway base URL saved (${saved.normalized}).`
        : "Gateway base URL reset to same-origin."
    );
  };

  const handleResetBaseUrl = () => {
    setUrlError(null);
    setStoredBaseUrl("");
    setUrlInput("");
    onChangeGatewayBaseUrl("");
    setUrlSavedMsg("Gateway base URL reset to same-origin.");
  };

  const handleAdminTokenChange = (next: string) => {
    setAdminToken(next);
    setSessionAdminToken(next);
  };

  const handleClearAdminToken = () => {
    setAdminToken("");
    clearSessionAdminToken();
    setSelfTestError(null);
    setOpError(null);
  };

  const handleBackfill = async () => {
    setOpBusy("backfill");
    setOpMessage(null);
    setOpError(null);
    setSessionAdminToken(adminToken);
    apiClient.setBaseUrl(gatewayBaseUrl);

    const res = await apiClient.triggerBackfill(adminToken);
    if (res.networkError || !res.envelope) {
      setOpError(res.networkError ?? "Backfill request failed.");
    } else if (!res.envelope.ok) {
      setOpError(
        `${res.envelope.error.code} (HTTP ${res.httpStatus}): ${res.envelope.error.message}`
      );
    } else {
      setOpMessage(
        res.envelope.data.started
          ? "Backfill started in background. Progress updates every 20s."
          : `Backfill status: ${res.envelope.data.status.state} (${res.envelope.data.status.progress_pct}%).`
      );
      void gateway.refresh();
    }
    setOpBusy(null);
  };

  const handlePollNow = async () => {
    setOpBusy("poll");
    setOpMessage(null);
    setOpError(null);
    setSessionAdminToken(adminToken);
    apiClient.setBaseUrl(gatewayBaseUrl);

    const res = await apiClient.triggerPollNow(adminToken);
    if (res.networkError || !res.envelope) {
      setOpError(res.networkError ?? "Poll request failed.");
    } else if (!res.envelope.ok) {
      setOpError(
        `${res.envelope.error.code} (HTTP ${res.httpStatus}): ${res.envelope.error.message}`
      );
    } else {
      const d = res.envelope.data;
      setOpMessage(
        d.executed
          ? `Poll complete (${d.data_status}): ${d.candles_inserted} inserted, ${d.candles_rejected} rejected${d.quote_price !== null ? `, price ${d.quote_price.toFixed(2)}` : ""}.`
          : `Poll skipped: ${d.skipped_reason ?? "not due"}.`
      );
      void gateway.refresh();
      void loadDataQuality(dqTypeFilter);
    }
    setOpBusy(null);
  };

  const handleGapRepair = async () => {
    setOpBusy("gaps");
    setOpMessage(null);
    setOpError(null);
    setSessionAdminToken(adminToken);
    apiClient.setBaseUrl(gatewayBaseUrl);

    const res = await apiClient.triggerGapRepair(adminToken);
    if (res.networkError || !res.envelope) {
      setOpError(res.networkError ?? "Gap repair request failed.");
    } else if (!res.envelope.ok) {
      setOpError(
        `${res.envelope.error.code} (HTTP ${res.httpStatus}): ${res.envelope.error.message}`
      );
    } else {
      const d = res.envelope.data;
      setOpMessage(
        `Gap scan checked ${d.checked_slots} 15m slots: ${d.missing_found} missing, ${d.candles_inserted} inserted, ${d.gaps_resolved} resolved.`
      );
      void gateway.refresh();
      void loadDataQuality(dqTypeFilter);
    }
    setOpBusy(null);
  };

  const handleRunSoakReport = async () => {
    setSoakLoading(true);
    setSoakError(null);
    setSessionAdminToken(adminToken);
    apiClient.setBaseUrl(gatewayBaseUrl);

    const res = await apiClient.getSoakReport(adminToken, soakHours);
    if (res.networkError || !res.envelope) {
      setSoakReport(null);
      setSoakError(res.networkError ?? "Failed to generate soak report.");
    } else if (!res.envelope.ok) {
      setSoakReport(null);
      setSoakError(
        `${res.envelope.error.code} (HTTP ${res.httpStatus}): ${res.envelope.error.message}`
      );
    } else {
      setSoakReport(res.envelope.data);
    }
    setSoakLoading(false);
  };

  const handleRunSelfTest = async (e: FormEvent) => {
    e.preventDefault();
    setRunningSelfTest(true);
    setSelfTestError(null);

    setSessionAdminToken(adminToken);
    apiClient.setBaseUrl(gatewayBaseUrl);

    const res = await apiClient.runSelfTest(adminToken);

    if (res.networkError || !res.envelope) {
      setSelfTestResult(null);
      setSelfTestError(
        res.networkError ?? "Failed to execute diagnostics self-test."
      );
    } else if (!res.envelope.ok) {
      setSelfTestResult(null);
      setSelfTestError(
        `${res.envelope.error.code} (HTTP ${res.httpStatus}): ${res.envelope.error.message}`
      );
    } else {
      setSelfTestResult(res.envelope.data);
      void gateway.refresh();
    }

    setRunningSelfTest(false);
  };

  const cfg = gateway.configStatus;
  const ms = gateway.marketStatus;
  const anyProviderConfigured = Boolean(cfg?.oanda || cfg?.twelveData);

  const configRows: ConfigRow[] = [
    {
      service: "OANDA v20 (Primary)",
      role: `Primary XAU_USD -> XAU/USD pricing & M15/D candles (${cfg?.oandaEnv ?? "practice"})`,
      configured: cfg?.oanda ?? false,
      envVars: "OANDA_API_TOKEN, OANDA_ACCOUNT_ID, OANDA_ENV",
      instructions:
        "Add both API token and account ID in server Secrets for live bid/ask spreads and tick volume.",
    },
    {
      service: "Twelve Data (Fallback)",
      role: "Secondary XAU/USD REST fallback with credit budget tracking",
      configured: cfg?.twelveData ?? false,
      envVars: "TWELVE_DATA_API_KEY, TWELVE_DATA_PLAN",
      instructions:
        "Set TWELVE_DATA_API_KEY in server Secrets for automatic failover (uses ASSUMED_SPREAD_USD).",
    },
    {
      service: "PostgreSQL Database",
      role: "Shared gateway & ML storage (Supabase/Neon Supavisor compatible)",
      configured: cfg?.database ?? false,
      envVars: "DATABASE_URL, DATABASE_SSL",
      instructions:
        "Provide a PostgreSQL connection URI in server Secrets. Gateway applies migrations under advisory lock on boot.",
    },
    {
      service: "ML Service (Python FastAPI)",
      role: "Indicators, swings, patterns, S/R levels, 4-TF alignment & regimes (Steps 5–16)",
      configured: cfg?.mlService ?? false,
      envVars: "ML_SERVICE_URL, ML_SERVICE_TOKEN",
      instructions:
        "Point ML_SERVICE_URL to the Python FastAPI service and set the shared X-Service-Token in ML_SERVICE_TOKEN.",
    },
    {
      service: "Finnhub Economic Calendar",
      role: "US & G7 high-impact macro release calendar & ±30m event-risk lockout (Step 9)",
      configured: cfg?.finnhub ?? false,
      envVars: "FINNHUB_API_KEY, EVENT_RISK_BEFORE_MIN, EVENT_RISK_AFTER_MIN",
      instructions:
        "Configure FINNHUB_API_KEY in server Secrets. Degrades cleanly to UNAVAILABLE if calendar endpoint is not enabled on plan.",
    },
    {
      service: "FRED Macro Series",
      role: "Daily 10Y Real Yield (DFII10), 10Y Nominal (DGS10), Broad USD (DTWEXBGS), Breakeven (T10YIE)",
      configured: cfg?.fred ?? false,
      envVars: "FRED_API_KEY",
      instructions:
        "Configure FRED_API_KEY in server Secrets for daily macro driver sparklines and conservative available_at tracking.",
    },
    {
      service: "Gemini API",
      role: "Server-side quantitative market commentary (Step 10+)",
      configured: cfg?.gemini ?? false,
      envVars: "GEMINI_API_KEY",
      instructions:
        "Configure GEMINI_API_KEY in AI Studio Secrets or Cloud Run Secret Manager. Never expose to frontend.",
    },
    {
      service: "Admin Operations & Diagnostics",
      role: "Protects backfill, poll-now, gap-repair, and selftest via X-Admin-Token",
      configured: cfg?.adminToken ?? false,
      envVars: "ADMIN_TOKEN",
      instructions:
        "Set a high-entropy secret in ADMIN_TOKEN on the server, then enter it below for this browser session.",
    },
  ];

  return (
    <div className="space-y-7">
      <div className="space-y-1">
        <h1 className="text-xl font-semibold tracking-tight text-white">
          Settings & Market Data Operations
        </h1>
        <p className="text-sm text-[#A0A7B4] max-w-2xl">
          Configure gateway connectivity, manage XAU/USD ingestion and backfill,
          audit data quality events, and run non-destructive diagnostics.
        </p>
      </div>

      {/* 1. Gateway Connection (Configurable baseUrl for Desktop / Tauri) */}
      <section
        aria-labelledby="gateway-url-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-6 space-y-4"
      >
        <div>
          <h2
            id="gateway-url-heading"
            className="text-sm font-semibold text-white"
          >
            Gateway API Base URL
          </h2>
          <p className="text-xs text-[#A0A7B4] mt-1">
            Leave blank to use the current origin (standard web mode), or point
            to a remote Cloud Run gateway URL when running inside a future Tauri
            desktop client.
          </p>
        </div>

        <form
          onSubmit={handleSaveBaseUrl}
          className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3"
        >
          <label htmlFor="gateway-base-url" className="sr-only">
            Gateway API Base URL
          </label>
          <input
            id="gateway-base-url"
            type="text"
            value={urlInput}
            onChange={(e) => {
              setUrlInput(e.target.value);
              setUrlError(null);
              setUrlSavedMsg(null);
            }}
            placeholder="Same-origin (default) or https://aurum-gateway.run.app"
            className="flex-1 h-10 px-3.5 rounded-md bg-[#0B0E14] border border-[#252E3F] text-sm font-mono text-white placeholder:text-[#A0A7B4]/60 focus:outline-none focus:border-[#D4AF37]"
          />

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="submit"
              className="inline-flex items-center justify-center gap-1.5 h-10 px-4 rounded-md text-xs font-medium bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]"
            >
              <Save className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Save URL</span>
            </button>
            <button
              type="button"
              onClick={handleResetBaseUrl}
              className="inline-flex items-center justify-center gap-1.5 h-10 px-3.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-[#A0A7B4] hover:text-white hover:border-[#37445C] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Same-Origin</span>
            </button>
          </div>
        </form>

        {urlError ? (
          <p className="text-xs text-[#F6465D]" role="alert">
            {urlError}
          </p>
        ) : null}
        {urlSavedMsg ? (
          <p className="text-xs text-[#00C087]" role="status">
            {urlSavedMsg}
          </p>
        ) : null}
      </section>

      {/* 2. Market Data Operations (Step 2) */}
      <section
        aria-labelledby="market-ops-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-6 space-y-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#252E3F] pb-4">
          <div>
            <h2
              id="market-ops-heading"
              className="text-sm font-semibold text-white flex items-center gap-2"
            >
              <Database className="w-4 h-4 text-[#D4AF37]" aria-hidden="true" />
              <span>Market Data Operations</span>
            </h2>
            <p className="text-xs text-[#A0A7B4] mt-1">
              Live OANDA / Twelve Data status, stored XAU/USD candle inventory,
              credit budget, historical backfill, and gap repair controls.
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <DataStatusPill status={gateway.dataStatus} />
            <button
              type="button"
              onClick={() => void gateway.refresh()}
              disabled={gateway.refreshing}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-[#A0A7B4] hover:text-white cursor-pointer"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${gateway.refreshing ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {!anyProviderConfigured && !gateway.loading ? (
          <div className="p-4 rounded-md bg-[#151A23] border border-[#252E3F] space-y-2 text-xs">
            <div className="font-medium text-[#D4AF37]">
              No Market Data Provider Configured
            </div>
            <p className="text-[#A0A7B4] leading-relaxed">
              AURUM does not simulate prices or historical candles. To begin
              ingesting real XAU/USD bars, configure{" "}
              <span className="font-mono text-white">OANDA_API_TOKEN</span> and{" "}
              <span className="font-mono text-white">OANDA_ACCOUNT_ID</span>{" "}
              (recommended primary with live bid/ask &amp; tick volume) or{" "}
              <span className="font-mono text-white">TWELVE_DATA_API_KEY</span>{" "}
              in server Secrets, along with{" "}
              <span className="font-mono text-white">DATABASE_URL</span> and{" "}
              <span className="font-mono text-white">ADMIN_TOKEN</span>.
            </p>
          </div>
        ) : null}

        {ms ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Active Provider</div>
              <div className="font-mono text-sm font-semibold text-white uppercase">
                {ms.active_provider}
                {ms.fallback_active ? (
                  <span className="ml-2 text-[11px] text-[#D4AF37]">
                    FALLBACK
                  </span>
                ) : null}
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] tabular-nums">
                Circuit: {ms.circuit_state} · Poll: {ms.poll_interval_effective_s}s
              </div>
            </div>

            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Credits &amp; Requests Today</div>
              <div className="font-mono text-sm font-semibold text-white tabular-nums">
                {ms.credits.credits_used_today} credits · {ms.credits.requests_today} req
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] tabular-nums">
                {ms.credits.daily_limit !== null
                  ? `Limit ${ms.credits.daily_limit}/day (${ms.credits.remaining_daily_pct ?? 0}% left)`
                  : "No hard daily credit cap"}
              </div>
            </div>

            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Stored 15min Candles</div>
              <div className="font-mono text-sm font-semibold text-white tabular-nums">
                {ms.candles_15m.count.toLocaleString()}
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] tabular-nums">
                {formatDateRange(ms.candles_15m.earliest, ms.candles_15m.latest)}
              </div>
            </div>

            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Stored 1d Candles &amp; Gaps</div>
              <div className="font-mono text-sm font-semibold text-white tabular-nums">
                {ms.candles_1d.count.toLocaleString()} daily · {ms.gaps.last_24h} /{" "}
                {ms.gaps.last_7d} gaps
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] tabular-nums">
                {formatDateRange(ms.candles_1d.earliest, ms.candles_1d.latest)}
              </div>
            </div>
          </div>
        ) : null}

        {/* Backfill Progress Bar */}
        {ms ? (
          <div className="space-y-2 pt-2 border-t border-[#252E3F]">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-[#A0A7B4]">
                Historical Backfill:{" "}
                <strong className="font-mono text-white">
                  {ms.backfill.state}
                </strong>
                {ms.backfill.earliest_reached ? (
                  <span className="ml-2 font-mono text-[#A0A7B4]">
                    (earliest {ms.backfill.earliest_reached.slice(0, 10)})
                  </span>
                ) : null}
              </span>
              <span className="font-mono tabular-nums text-white">
                {ms.backfill.progress_pct.toFixed(1)}% ·{" "}
                {ms.backfill.candles_inserted.toLocaleString()} inserted
              </span>
            </div>
            <div className="h-2 w-full rounded bg-[#0B0E14] border border-[#252E3F] overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  ms.backfill.state === "FAILED"
                    ? "bg-[#F6465D]"
                    : ms.backfill.state === "COMPLETED"
                      ? "bg-[#00C087]"
                      : "bg-[#D4AF37]"
                }`}
                style={{ width: `${Math.min(100, Math.max(0, ms.backfill.progress_pct))}%` }}
              />
            </div>
            {ms.backfill.error ? (
              <p className="text-xs font-mono text-[#F6465D]">
                {ms.backfill.error}
              </p>
            ) : null}
          </div>
        ) : null}

        {/* Admin Operations Action Row (reuses sessionStorage X-Admin-Token) */}
        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button
            type="button"
            onClick={() => void handleBackfill()}
            disabled={opBusy !== null}
            className="inline-flex items-center gap-1.5 h-9 px-4 rounded-md text-xs font-medium bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <DownloadCloud className="w-3.5 h-3.5" aria-hidden="true" />
            <span>
              {opBusy === "backfill"
                ? "Starting Backfill..."
                : "Start / Resume Backfill"}
            </span>
          </button>

          <button
            type="button"
            onClick={() => void handlePollNow()}
            disabled={opBusy !== null}
            className="inline-flex items-center gap-1.5 h-9 px-3.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-white hover:border-[#D4AF37]/60 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${opBusy === "poll" ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>{opBusy === "poll" ? "Polling..." : "Run Poll Now"}</span>
          </button>

          <button
            type="button"
            onClick={() => void handleGapRepair()}
            disabled={opBusy !== null}
            className="inline-flex items-center gap-1.5 h-9 px-3.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-white hover:border-[#D4AF37]/60 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Wrench className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{opBusy === "gaps" ? "Repairing..." : "Repair Gaps"}</span>
          </button>

          <span className="text-[11px] text-[#A0A7B4]">
            Uses X-Admin-Token from sessionStorage below.
          </span>
        </div>

        {opError ? (
          <div
            role="alert"
            className="p-3.5 rounded-md bg-[#F6465D]/10 border border-[#F6465D]/35 text-xs font-mono text-[#F6465D]"
          >
            {opError}
          </div>
        ) : null}
        {opMessage ? (
          <div
            role="status"
            className="p-3.5 rounded-md bg-[#00C087]/10 border border-[#00C087]/35 text-xs font-mono text-[#00C087]"
          >
            {opMessage}
          </div>
        ) : null}

        {/* Data Integrity & Soak Report Sub-Panel (Step 4) */}
        <div className="pt-5 border-t border-[#252E3F] space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-semibold text-white flex items-center gap-1.5">
                <ClipboardCheck
                  className="w-3.5 h-3.5 text-[#D4AF37]"
                  aria-hidden="true"
                />
                <span>Data Integrity &amp; Soak Report</span>
              </h3>
              <p className="text-xs text-[#A0A7B4] mt-0.5">
                Audits 15m calendar coverage, duplicate count (= 0), OHLC
                validity, spread coverage, and p95 ingestion latency via{" "}
                <span className="font-mono text-white/80">
                  GET /api/admin/soak-report
                </span>
                .
              </p>
            </div>

            <div className="flex items-center gap-2">
              <div
                role="group"
                aria-label="Soak report window"
                className="inline-flex items-center rounded-md bg-[#0B0E14] border border-[#252E3F] p-0.5"
              >
                {[
                  { hours: 24, label: "24h" },
                  { hours: 48, label: "48h" },
                  { hours: 168, label: "7d" },
                ].map((opt) => (
                  <button
                    key={opt.hours}
                    type="button"
                    onClick={() => setSoakHours(opt.hours)}
                    className={`px-2.5 py-1 rounded text-xs font-mono font-medium transition-colors whitespace-nowrap cursor-pointer ${
                      soakHours === opt.hours
                        ? "bg-[#D4AF37] text-[#0B0E14]"
                        : "text-[#A0A7B4] hover:text-white"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => void handleRunSoakReport()}
                disabled={soakLoading}
                className="inline-flex items-center gap-1.5 h-8 px-3.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#D4AF37]/50 text-[#D4AF37] hover:bg-[#D4AF37] hover:text-[#0B0E14] disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <ClipboardCheck className="w-3.5 h-3.5" aria-hidden="true" />
                <span>
                  {soakLoading ? "Computing..." : "Run Soak Report"}
                </span>
              </button>
            </div>
          </div>

          {soakError ? (
            <div
              role="alert"
              className="p-3.5 rounded-md bg-[#F6465D]/10 border border-[#F6465D]/35 text-xs font-mono text-[#F6465D]"
            >
              {soakError}
            </div>
          ) : null}

          {soakReport ? (
            <div className="rounded-md bg-[#151A23] border border-[#252E3F] p-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#A0A7B4] tabular-nums">
                <span>
                  Window ({soakReport.window_hours}h):{" "}
                  {soakReport.from.replace("T", " ").slice(0, 16)} →{" "}
                  {soakReport.to.replace("T", " ").slice(0, 16)} UTC
                </span>
                <span className="uppercase">
                  Provider: {soakReport.active_provider} ·{" "}
                  {soakReport.data_status}
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 text-xs">
                <div>
                  <div className="text-[11px] text-[#A0A7B4]">Coverage</div>
                  <div
                    className={`font-mono font-semibold tabular-nums mt-0.5 ${
                      soakReport.coverage_pct === null
                        ? "text-[#A0A7B4]"
                        : soakReport.coverage_pct >= 99
                          ? "text-[#00C087]"
                          : soakReport.coverage_pct >= 95
                            ? "text-[#D4AF37]"
                            : "text-[#F6465D]"
                    }`}
                  >
                    {soakReport.coverage_pct !== null
                      ? `${soakReport.coverage_pct.toFixed(2)}%`
                      : "N/A"}
                  </div>
                  <div className="text-[10px] font-mono text-[#A0A7B4] tabular-nums">
                    {soakReport.stored_15m_candles}/
                    {soakReport.expected_15m_slots} slots
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-[#A0A7B4]">Duplicates</div>
                  <div
                    className={`font-mono font-semibold tabular-nums mt-0.5 ${
                      soakReport.duplicate_count === 0
                        ? "text-[#00C087]"
                        : "text-[#F6465D]"
                    }`}
                  >
                    {soakReport.duplicate_count}{" "}
                    <span className="text-[10px]">
                      {soakReport.duplicate_count === 0 ? "PASS" : "FAIL"}
                    </span>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-[#A0A7B4]">Invalid OHLC</div>
                  <div
                    className={`font-mono font-semibold tabular-nums mt-0.5 ${
                      soakReport.invalid_ohlc_count === 0
                        ? "text-[#00C087]"
                        : "text-[#F6465D]"
                    }`}
                  >
                    {soakReport.invalid_ohlc_count}{" "}
                    <span className="text-[10px]">
                      {soakReport.invalid_ohlc_count === 0 ? "PASS" : "FAIL"}
                    </span>
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-[#A0A7B4]">p95 Latency</div>
                  <div className="font-mono font-semibold text-white tabular-nums mt-0.5">
                    {soakReport.p95_ingestion_latency_s !== null
                      ? `${soakReport.p95_ingestion_latency_s.toFixed(1)}s`
                      : "—"}
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-[#A0A7B4]">
                    Spread Coverage
                  </div>
                  <div className="font-mono font-semibold text-white tabular-nums mt-0.5">
                    {soakReport.spread_coverage_pct !== null
                      ? `${soakReport.spread_coverage_pct.toFixed(1)}%`
                      : "—"}
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-[#A0A7B4]">
                    Revisions / Rej
                  </div>
                  <div className="font-mono font-semibold text-white tabular-nums mt-0.5">
                    {soakReport.revision_count} / {soakReport.rejected_count}
                  </div>
                </div>
              </div>

              <div className="pt-3 border-t border-[#252E3F]">
                <div className="text-[11px] font-medium text-[#A0A7B4] mb-2">
                  Missing Candle Events by Date (UTC)
                </div>
                {soakReport.missing_events_by_date.length === 0 ? (
                  <div className="text-xs font-mono text-[#00C087]">
                    Zero MISSING_CANDLE events recorded in this {soakReport.window_hours}h window.
                  </div>
                ) : (
                  <div className="overflow-x-auto border border-[#252E3F] rounded">
                    <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                      <thead>
                        <tr className="border-b border-[#252E3F] bg-[#0B0E14] text-[11px] text-[#A0A7B4]">
                          <th className="py-1.5 px-3">Date (UTC)</th>
                          <th className="py-1.5 px-3 text-right">
                            Missing 15m Slots
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#252E3F]">
                        {soakReport.missing_events_by_date.map((row) => (
                          <tr key={row.date}>
                            <td className="py-1.5 px-3 text-white">
                              {row.date}
                            </td>
                            <td className="py-1.5 px-3 text-right text-[#D4AF37]">
                              {row.count}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          ) : null}
        </div>
      </section>

      {/* 3. Data Quality Events Table */}
      <section
        aria-labelledby="dq-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg overflow-hidden"
      >
        <div className="px-6 py-4 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 id="dq-heading" className="text-sm font-semibold text-white">
              Data Quality Events
            </h2>
            <p className="text-xs text-[#A0A7B4] mt-0.5">
              Recent anomalies from{" "}
              <span className="font-mono text-white/80">
                GET /api/market/data-quality
              </span>
              . Scheduled gold closures are never flagged as missing data.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <label htmlFor="dq-type-filter" className="sr-only">
              Filter by event type
            </label>
            <select
              id="dq-type-filter"
              value={dqTypeFilter}
              onChange={(e) =>
                setDqTypeFilter(e.target.value as "" | DataQualityEventType)
              }
              className="h-8 px-2.5 rounded-md bg-[#0B0E14] border border-[#252E3F] text-xs font-mono text-white focus:outline-none focus:border-[#D4AF37]"
            >
              {DQ_FILTER_OPTIONS.map((opt) => (
                <option key={opt.label} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => void loadDataQuality(dqTypeFilter)}
              disabled={dqLoading}
              className="inline-flex items-center gap-1.5 h-8 px-3 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-[#A0A7B4] hover:text-white cursor-pointer"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${dqLoading ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span>Reload</span>
            </button>
          </div>
        </div>

        {dqError ? (
          <div className="p-6 text-xs font-mono text-[#F6465D]">{dqError}</div>
        ) : dqEvents.length === 0 ? (
          <div className="p-6 text-xs text-[#A0A7B4]">
            {cfg?.database
              ? "No data quality events recorded for this filter."
              : "Connect PostgreSQL (DATABASE_URL) to record and inspect data quality events."}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#252E3F] bg-[#151A23]/60 text-[11px] font-medium text-[#A0A7B4]">
                  <th className="py-2.5 px-6">Detected (UTC)</th>
                  <th className="py-2.5 px-4">Type</th>
                  <th className="py-2.5 px-4">Timeframe</th>
                  <th className="py-2.5 px-4">Candle Open</th>
                  <th className="py-2.5 px-4">State</th>
                  <th className="py-2.5 px-6">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#252E3F] text-xs">
                {dqEvents.map((ev) => (
                  <tr
                    key={ev.id}
                    className="hover:bg-[#151A23]/40 transition-colors"
                  >
                    <td className="py-2.5 px-6 font-mono tabular-nums text-[#A0A7B4] whitespace-nowrap">
                      {ev.detected_at.replace("T", " ").slice(0, 19)}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-white whitespace-nowrap">
                      {ev.event_type}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-[#A0A7B4] whitespace-nowrap">
                      {ev.timeframe ?? "—"}
                    </td>
                    <td className="py-2.5 px-4 font-mono tabular-nums text-[#A0A7B4] whitespace-nowrap">
                      {ev.candle_timestamp
                        ? ev.candle_timestamp.replace("T", " ").slice(0, 19)
                        : "—"}
                    </td>
                    <td className="py-2.5 px-4 font-mono whitespace-nowrap">
                      {ev.resolved_at ? (
                        <span className="text-[#00C087]">RESOLVED</span>
                      ) : (
                        <span className="text-[#D4AF37]">OPEN</span>
                      )}
                    </td>
                    <td className="py-2.5 px-6 font-mono text-[11px] text-[#A0A7B4] max-w-md truncate">
                      {ev.details ? JSON.stringify(ev.details) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 4. Provider & Secret Configuration Table */}
      <section
        aria-labelledby="config-table-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg overflow-hidden"
      >
        <div className="px-6 py-4 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2
              id="config-table-heading"
              className="text-sm font-semibold text-white"
            >
              Provider &amp; Secret Configuration
            </h2>
            <p className="text-xs text-[#A0A7B4] mt-0.5">
              Read-only boolean readiness from{" "}
              <span className="font-mono text-white/80">
                GET /api/system/config-status
              </span>
              . Secret values never leave the server.
            </p>
          </div>
          {cfg ? (
            <span className="font-mono text-xs text-[#A0A7B4]">
              Active:{" "}
              <strong className="text-white uppercase font-medium">
                {cfg.activeProvider}
              </strong>{" "}
              · Fallback:{" "}
              <strong className="text-white uppercase font-medium">
                {cfg.fallbackProvider}
              </strong>
            </span>
          ) : null}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#252E3F] bg-[#151A23]/60 text-[11px] font-medium text-[#A0A7B4]">
                <th className="py-3 px-6">Service</th>
                <th className="py-3 px-4">Status</th>
                <th className="py-3 px-4">Environment Variables</th>
                <th className="py-3 px-6">Setup Instructions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#252E3F] text-xs">
              {configRows.map((row) => (
                <tr
                  key={row.service}
                  className="hover:bg-[#151A23]/40 transition-colors"
                >
                  <td className="py-3.5 px-6 align-top">
                    <div className="font-medium text-white whitespace-nowrap">
                      {row.service}
                    </div>
                    <div className="text-[11px] text-[#A0A7B4] mt-0.5">
                      {row.role}
                    </div>
                  </td>
                  <td className="py-3.5 px-4 align-top whitespace-nowrap">
                    {gateway.loading ? (
                      <span className="font-mono text-[#A0A7B4]">Checking</span>
                    ) : !cfg ? (
                      <span className="font-mono text-[#F6465D]">
                        Unavailable
                      </span>
                    ) : row.configured ? (
                      <span className="font-mono font-medium text-[#00C087]">
                        Yes · Configured
                      </span>
                    ) : (
                      <span className="font-mono font-medium text-[#A0A7B4]">
                        No · Not set
                      </span>
                    )}
                  </td>
                  <td className="py-3.5 px-4 align-top font-mono text-[11px] text-white/85 whitespace-nowrap">
                    {row.envVars}
                  </td>
                  <td className="py-3.5 px-6 align-top text-[#A0A7B4] max-w-md leading-relaxed">
                    {row.instructions}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5. Diagnostics Self-Test Runner */}
      <section
        aria-labelledby="diagnostics-heading"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-6 space-y-5"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2
              id="diagnostics-heading"
              className="text-sm font-semibold text-white flex items-center gap-2"
            >
              <ShieldCheck
                className="w-4 h-4 text-[#D4AF37]"
                aria-hidden="true"
              />
              <span>Diagnostics Self-Test Runner</span>
            </h2>
            <p className="text-xs text-[#A0A7B4] mt-1">
              Executes{" "}
              <span className="font-mono text-white/80">
                POST /api/diagnostics/selftest
              </span>{" "}
              (15 checks): config, DB connectivity, migrations, candle
              constraints, DST calendar, HTF aggregation, provider connectivity,
              ingest idempotency, WebSocket loopback, snapshot freshness, ML
              service reachability, Finnhub/FRED status, and event-risk boundary
              computation (0 rows persisted).
            </p>
          </div>
          <span className="font-mono text-[11px] text-[#A0A7B4]">
            Token scope: sessionStorage only
          </span>
        </div>

        <form
          onSubmit={handleRunSelfTest}
          className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3"
        >
          <div className="relative flex-1">
            <label htmlFor="admin-token-input" className="sr-only">
              X-Admin-Token
            </label>
            <input
              id="admin-token-input"
              type={showToken ? "text" : "password"}
              value={adminToken}
              onChange={(e) => handleAdminTokenChange(e.target.value)}
              autoComplete="off"
              placeholder="Enter X-Admin-Token (stored in sessionStorage for this tab only)"
              className="w-full h-10 pl-3.5 pr-10 rounded-md bg-[#0B0E14] border border-[#252E3F] text-sm font-mono text-white placeholder:text-[#A0A7B4]/60 focus:outline-none focus:border-[#D4AF37]"
            />
            <button
              type="button"
              onClick={() => setShowToken((prev) => !prev)}
              aria-label={showToken ? "Hide admin token" : "Show admin token"}
              className="absolute right-2.5 top-1/2 -translate-y-1/2 p-1 text-[#A0A7B4] hover:text-white cursor-pointer"
            >
              {showToken ? (
                <EyeOff className="w-4 h-4" aria-hidden="true" />
              ) : (
                <Eye className="w-4 h-4" aria-hidden="true" />
              )}
            </button>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="submit"
              disabled={runningSelfTest}
              className="inline-flex items-center justify-center gap-1.5 h-10 px-4 rounded-md text-xs font-medium bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]"
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{runningSelfTest ? "Running..." : "Run Self-Test"}</span>
            </button>

            <button
              type="button"
              onClick={handleClearAdminToken}
              disabled={!adminToken}
              className="inline-flex items-center justify-center gap-1.5 h-10 px-3.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-[#A0A7B4] hover:text-white disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]"
            >
              <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Clear</span>
            </button>
          </div>
        </form>

        {selfTestError ? (
          <div
            role="alert"
            className="p-4 rounded-md bg-[#F6465D]/10 border border-[#F6465D]/35 text-xs text-[#F6465D] font-mono"
          >
            {selfTestError}
          </div>
        ) : null}

        {selfTestResult ? (
          <div className="space-y-3 pt-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-3">
                <span className="text-[#A0A7B4]">Overall Result:</span>
                <span
                  className={`font-mono font-semibold ${
                    selfTestResult.overall === "PASS"
                      ? "text-[#00C087]"
                      : selfTestResult.overall === "PARTIAL"
                        ? "text-[#D4AF37]"
                        : "text-[#F6465D]"
                  }`}
                >
                  {selfTestResult.overall}
                </span>
              </div>
              <div className="font-mono text-[11px] text-[#A0A7B4] tabular-nums">
                Executed {selfTestResult.executed_at} · 0 rows persisted
              </div>
            </div>

            <div className="overflow-x-auto border border-[#252E3F] rounded-md">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-[#252E3F] bg-[#151A23] text-[11px] font-medium text-[#A0A7B4]">
                    <th className="py-2.5 px-4">Check</th>
                    <th className="py-2.5 px-4">Status</th>
                    <th className="py-2.5 px-4 text-right">Duration</th>
                    <th className="py-2.5 px-4">Message</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#252E3F] text-xs bg-[#0B0E14]/50">
                  {selfTestResult.checks.map((check) => (
                    <tr key={check.name}>
                      <td className="py-2.5 px-4 font-mono text-white whitespace-nowrap">
                        {check.name}
                      </td>
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <SelfTestStatusText status={check.status} />
                      </td>
                      <td className="py-2.5 px-4 font-mono tabular-nums text-right text-[#A0A7B4] whitespace-nowrap">
                        {check.duration_ms.toFixed(2)} ms
                      </td>
                      <td className="py-2.5 px-4 text-[#A0A7B4]">
                        {check.message}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}
      </section>
    </div>
  );
}
