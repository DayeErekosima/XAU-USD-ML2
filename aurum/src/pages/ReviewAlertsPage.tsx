import { useCallback, useEffect, useState } from "react";
import {
  BellRing,
  CheckCircle2,
  RefreshCw,
  Send,
  ShieldCheck,
  Smartphone,
  TrendingDown,
  TrendingUp,
  Minus,
  AlertTriangle,
} from "lucide-react";

interface TradeLevels {
  entry_type: string;
  entry: number;
  sl: number;
  partial_tp_50: number;
  full_tp: number;
  atr_usd: number;
}

interface CandleCard {
  timestamp: string;
  price_now: number;
  p_down: number;
  p_flat: number;
  p_up: number;
  regime_ok: boolean;
  adx14: number;
  atr_ratio: number;
  decision: "BUY" | "SELL" | "NO TRADE";
  levels: TradeLevels | null;
}

interface EngineInfo {
  id: string;
  name: string;
  timeframe: string;
  role: string;
  description: string;
  stats: {
    win_rate: number;
    profit_factor: number;
    max_dd: number;
    return_pct: number;
    freq_per_mo: number;
    dir_acc: number;
  };
  current: CandleCard;
  last_signal: {
    timestamp: string;
    decision: "BUY" | "SELL";
    price_now: number;
    confidence: number;
    levels: TradeLevels | null;
  } | null;
  h1_bias?: string;
  h4_bias?: string;
}

interface ReviewSnapshot {
  generated_at: string;
  instrument: string;
  model_family: string;
  aurum_rules: {
    skip_sideways: string;
    skip_low_vol: string;
    partial_tp: string;
  };
  engines: EngineInfo[];
  recent_15m: CandleCard[];
  recent_4h: CandleCard[];
}

interface AlertsConfigState {
  enabled: boolean;
  ntfyEnabled: boolean;
  ntfyServer: string;
  ntfyTopic: string;
  telegramEnabled: boolean;
  telegramBotTokenSet: boolean;
  telegramChatId: string;
  webhookEnabled: boolean;
  webhookUrlSet: boolean;
  enabledEngines: string[];
}

interface Live1hData {
  timestamp: string;
  price_now: number;
  p_up: number;
  p_flat: number;
  p_down: number;
  decision: "BUY" | "SELL" | "NO TRADE";
  horizon: string;
}

interface ReviewAlertsPageProps {
  gatewayBaseUrl: string;
}

function decisionStyles(d: string) {
  if (d === "BUY") {
    return {
      pill: "bg-[#10B981]/15 text-[#10B981] border-[#10B981]/40",
      border: "border-[#10B981]/30",
      Icon: TrendingUp,
    };
  }
  if (d === "SELL") {
    return {
      pill: "bg-[#EF4444]/15 text-[#F87171] border-[#EF4444]/40",
      border: "border-[#EF4444]/30",
      Icon: TrendingDown,
    };
  }
  return {
    pill: "bg-white/[0.06] text-[#94A3B8] border-white/[0.1]",
    border: "border-white/[0.07]",
    Icon: Minus,
  };
}

function formatTs(iso: string) {
  return iso.replace("T", " ").slice(0, 16) + " UTC";
}

export function ReviewAlertsPage({ gatewayBaseUrl }: ReviewAlertsPageProps) {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");
  const [snapshot, setSnapshot] = useState<ReviewSnapshot | null>(null);
  const [live1h, setLive1h] = useState<Live1hData | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [feedTf, setFeedTf] = useState<"15m" | "4h">("15m");

  const [alerts, setAlerts] = useState<AlertsConfigState>({
    enabled: false,
    ntfyEnabled: true,
    ntfyServer: "https://ntfy.sh",
    ntfyTopic: "",
    telegramEnabled: false,
    telegramBotTokenSet: false,
    telegramChatId: "",
    webhookEnabled: false,
    webhookUrlSet: false,
    enabledEngines: [
      "live_1h_prob_alert",
      "m15_trend_pullback",
      "m15_mtf_h1_h4",
      "m15_sniper_bounce",
      "h4_macro_sniper",
    ],
  });
  const [telegramTokenInput, setTelegramTokenInput] = useState("");
  const [webhookUrlInput, setWebhookUrlInput] = useState("");
  const [savingAlerts, setSavingAlerts] = useState(false);
  const [testingAlerts, setTestingAlerts] = useState(false);
  const [alertFeedback, setAlertFeedback] = useState<{
    ok: boolean;
    message: string;
  } | null>(null);

  const loadSnapshot = useCallback(async () => {
    try {
      setError(null);
      const resp = await fetch(`${apiBase}/api/review/snapshot`);
      const json = await resp.json();
      if (!resp.ok || !json.ok) {
        throw new Error(json.error || `HTTP ${resp.status}`);
      }
      setSnapshot(json.data);
      if (json.live1h) {
        setLive1h(json.live1h);
      }
      if (json.alertsConfig) {
        setAlerts(json.alertsConfig);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [apiBase]);

  useEffect(() => {
    void loadSnapshot();
  }, [loadSnapshot]);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      const resp = await fetch(`${apiBase}/api/review/refresh`, {
        method: "POST",
      });
      const json = await resp.json();
      if (!resp.ok || !json.ok) {
        throw new Error(json.error || `HTTP ${resp.status}`);
      }
      setSnapshot(json.data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRefreshing(false);
    }
  };

  const toggleEngine = (id: string) => {
    setAlerts((prev) => ({
      ...prev,
      enabledEngines: prev.enabledEngines.includes(id)
        ? prev.enabledEngines.filter((x) => x !== id)
        : [...prev.enabledEngines, id],
    }));
  };

  const handleSaveAlerts = async () => {
    setSavingAlerts(true);
    setAlertFeedback(null);
    try {
      const payload: Record<string, unknown> = {
        enabled: alerts.enabled,
        ntfyEnabled: alerts.ntfyEnabled,
        ntfyServer: alerts.ntfyServer,
        ntfyTopic: alerts.ntfyTopic,
        telegramEnabled: alerts.telegramEnabled,
        telegramChatId: alerts.telegramChatId,
        webhookEnabled: alerts.webhookEnabled,
        enabledEngines: alerts.enabledEngines,
      };
      if (telegramTokenInput.trim()) {
        payload.telegramBotToken = telegramTokenInput.trim();
      }
      if (webhookUrlInput.trim()) {
        payload.webhookUrl = webhookUrlInput.trim();
      }
      const resp = await fetch(`${apiBase}/api/review/alerts/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = await resp.json();
      if (!resp.ok || !json.ok) {
        throw new Error(json.error || `HTTP ${resp.status}`);
      }
      setAlerts(json.data);
      setTelegramTokenInput("");
      setWebhookUrlInput("");
      setAlertFeedback({ ok: true, message: "Phone alert settings saved." });
    } catch (err) {
      setAlertFeedback({
        ok: false,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSavingAlerts(false);
    }
  };

  const handleTestAlert = async () => {
    setTestingAlerts(true);
    setAlertFeedback(null);
    try {
      const resp = await fetch(`${apiBase}/api/review/alerts/test`, {
        method: "POST",
      });
      const json = await resp.json();
      if (!resp.ok || !json.ok) {
        const detail =
          json.error ||
          (Array.isArray(json.results)
            ? json.results
                .map((r: any) => `${r.channel}: ${r.error || r.status}`)
                .join("; ")
            : `HTTP ${resp.status}`);
        throw new Error(detail);
      }
      const okChannels = (json.results || [])
        .filter((r: any) => r.ok)
        .map((r: any) => r.channel);
      const failedChannels = (json.results || [])
        .filter((r: any) => !r.ok)
        .map((r: any) => `${r.channel} (${r.error || r.status})`);
      const parts = [];
      if (okChannels.length) parts.push(`Sent via ${okChannels.join(", ")}`);
      if (failedChannels.length)
        parts.push(`Failed: ${failedChannels.join("; ")}`);
      setAlertFeedback({
        ok: failedChannels.length === 0,
        message: parts.join(" | ") || "Test alert sent!",
      });
    } catch (err) {
      setAlertFeedback({
        ok: false,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setTestingAlerts(false);
    }
  };

  const handleReplayLast = async () => {
    setTestingAlerts(true);
    setAlertFeedback(null);
    try {
      const resp = await fetch(`${apiBase}/api/review/alerts/replay-last`, {
        method: "POST",
      });
      const json = await resp.json();
      if (!resp.ok || !json.ok) {
        throw new Error(json.error || `HTTP ${resp.status}`);
      }
      const okChannels = (json.results || [])
        .filter((r: any) => r.ok)
        .map((r: any) => r.channel);
      const failedChannels = (json.results || [])
        .filter((r: any) => !r.ok)
        .map((r: any) => `${r.channel} (${r.error || r.status})`);
      const parts = [];
      if (okChannels.length) parts.push(`Replayed last setup via ${okChannels.join(", ")}`);
      if (failedChannels.length) parts.push(`Failed: ${failedChannels.join("; ")}`);
      setAlertFeedback({
        ok: failedChannels.length === 0,
        message: parts.join(" | "),
      });
    } catch (err) {
      setAlertFeedback({
        ok: false,
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setTestingAlerts(false);
    }
  };

  if (loading) {
    return (
      <div className="p-6 lg:p-8 text-sm text-[#8B95A5]">
        Loading 3-Decision AI Review snapshot...
      </div>
    );
  }

  return (
    <div className="p-4 lg:p-8 max-w-[1440px] mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 bg-[#0C101B] border border-white/[0.06] rounded-2xl p-5">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <BellRing className="w-5 h-5 text-[#10B981]" />
            <h1 className="text-lg font-semibold text-white tracking-tight">
              3-Decision AI Review (BUY / SELL / NO TRADE)
            </h1>
            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-[#10B981]/12 text-[#10B981] border border-[#10B981]/25">
              Advisory Only · Live AURUM Untouched
            </span>
          </div>
          <p className="text-xs text-[#8B95A5]">
            {snapshot?.model_family ??
              "5-Model Cross-Family Ensemble (FastTCN + TFT + PatchTST + LightGBM + XGBoost)"}
          </p>
        </div>

        <div className="flex items-center gap-3">
          {snapshot?.generated_at ? (
            <span className="text-xs font-mono text-[#64748B]">
              Updated {formatTs(snapshot.generated_at)}
            </span>
          ) : null}
          <button
            type="button"
            onClick={() => void handleRefresh()}
            disabled={refreshing}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-[#111622] hover:bg-white/[0.08] border border-white/[0.08] text-xs font-medium text-white transition cursor-pointer disabled:opacity-50"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`}
            />
            {refreshing ? "Refreshing..." : "Refresh Signals"}
          </button>
        </div>
      </div>

      {error ? (
        <div className="flex items-center gap-2.5 px-4 py-3 rounded-xl bg-[#EF4444]/10 border border-[#EF4444]/30 text-xs text-[#FCA5A5]">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}

      {/* Live 1H Probability Rule Card (Up > Flat & Down / Vice Versa) */}
      {live1h ? (
        <div
          className={`bg-[#0C101B] border ${decisionStyles(live1h.decision).border} rounded-2xl p-5 flex flex-col gap-3`}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-[#10B981]/15 text-[#10B981]">
                  LIVE 15m / 1H ML
                </span>
                <span className="text-[11px] text-[#94A3B8] font-medium">
                  Automatic Phone Alert Every 15m Close
                </span>
              </div>
              <h2 className="text-base font-semibold text-white mt-1">
                1H Live Prob Rule (Up &gt; Flat &amp; Down → BUY | Down &gt; Flat &amp; Up → SELL)
              </h2>
            </div>
            <div
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl border font-mono text-xs font-bold ${decisionStyles(live1h.decision).pill}`}
            >
              {live1h.decision}
            </div>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs font-mono tabular-nums">
              <span className="text-[#F87171]">DOWN {live1h.p_down.toFixed(1)}%</span>
              <span className="text-[#94A3B8]">FLAT {live1h.p_flat.toFixed(1)}%</span>
              <span className="text-[#10B981]">UP {live1h.p_up.toFixed(1)}%</span>
            </div>
            <div className="h-2.5 w-full rounded-full overflow-hidden flex bg-white/[0.05]">
              <div style={{ width: `${live1h.p_down}%` }} className="bg-[#EF4444]/85" />
              <div style={{ width: `${live1h.p_flat}%` }} className="bg-[#64748B]/60" />
              <div style={{ width: `${live1h.p_up}%` }} className="bg-[#10B981]/90" />
            </div>
            <div className="flex items-center justify-between text-[11px] font-mono text-[#64748B]">
              <span>
                Live Price: <strong className="text-white">${live1h.price_now.toFixed(2)}</strong>
              </span>
              <span>Candle: {formatTs(live1h.timestamp)}</span>
            </div>
          </div>
        </div>
      ) : null}

      {/* 4 Live Engine Cards */}
      {snapshot ? (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {snapshot.engines.map((eng) => {
            const st = decisionStyles(eng.current.decision);
            const Icon = st.Icon;
            const lv = eng.current.levels ?? eng.last_signal?.levels ?? null;
            return (
              <div
                key={eng.id}
                className={`bg-[#0C101B] border ${st.border} rounded-2xl p-5 flex flex-col justify-between gap-4`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-white/[0.06] text-[#CBD5E1]">
                        {eng.timeframe}
                      </span>
                      <span className="text-[11px] text-[#10B981] font-medium">
                        {eng.role}
                      </span>
                      {eng.h1_bias && eng.h4_bias ? (
                        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-white/[0.05] text-[#94A3B8]">
                          H1:{eng.h1_bias} · H4:{eng.h4_bias}
                        </span>
                      ) : null}
                    </div>
                    <h2 className="text-base font-semibold text-white mt-1.5">
                      {eng.name}
                    </h2>
                    <p className="text-xs text-[#8B95A5] mt-0.5">
                      {eng.description}
                    </p>
                  </div>

                  <div
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl border font-mono text-xs font-bold shrink-0 ${st.pill}`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    {eng.current.decision}
                  </div>
                </div>

                {/* Probability Bar */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums">
                    <span className="text-[#F87171]">
                      DOWN {eng.current.p_down.toFixed(1)}%
                    </span>
                    <span className="text-[#94A3B8]">
                      FLAT {eng.current.p_flat.toFixed(1)}%
                    </span>
                    <span className="text-[#10B981]">
                      UP {eng.current.p_up.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 w-full rounded-full overflow-hidden flex bg-white/[0.05]">
                    <div
                      style={{ width: `${eng.current.p_down}%` }}
                      className="bg-[#EF4444]/80"
                    />
                    <div
                      style={{ width: `${eng.current.p_flat}%` }}
                      className="bg-[#64748B]/60"
                    />
                    <div
                      style={{ width: `${eng.current.p_up}%` }}
                      className="bg-[#10B981]/85"
                    />
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-[#64748B] font-mono">
                    <span>
                      Price: <strong className="text-white">${eng.current.price_now.toFixed(2)}</strong>
                    </span>
                    <span>
                      AURUM Regime:{" "}
                      <strong
                        className={
                          eng.current.regime_ok
                            ? "text-[#10B981]"
                            : "text-[#F59E0B]"
                        }
                      >
                        {eng.current.regime_ok ? "ACTIVE" : "SKIP CHOP"}
                      </strong>{" "}
                      (ADX {eng.current.adx14} · ATR {eng.current.atr_ratio}x)
                    </span>
                  </div>
                </div>

                {/* Verified OOS Stats */}
                <div className="grid grid-cols-5 gap-2 pt-2 border-t border-white/[0.06] text-center">
                  <div>
                    <div className="text-[10px] text-[#64748B] uppercase">WR</div>
                    <div className="text-xs font-mono font-semibold text-white">
                      {eng.stats.win_rate}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[#64748B] uppercase">PF</div>
                    <div className="text-xs font-mono font-semibold text-[#10B981]">
                      {eng.stats.profit_factor.toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[#64748B] uppercase">MaxDD</div>
                    <div className="text-xs font-mono font-semibold text-white">
                      {eng.stats.max_dd}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[#64748B] uppercase">DirAcc</div>
                    <div className="text-xs font-mono font-semibold text-white">
                      {eng.stats.dir_acc}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] text-[#64748B] uppercase">Freq</div>
                    <div className="text-xs font-mono font-semibold text-white">
                      {eng.stats.freq_per_mo}/mo
                    </div>
                  </div>
                </div>

                {/* Last Active Signal & Levels */}
                {eng.last_signal ? (
                  <div className="rounded-xl bg-[#111622] border border-white/[0.05] px-3.5 py-2.5 text-[11px] font-mono space-y-1">
                    <div className="flex items-center justify-between text-[#94A3B8]">
                      <span>
                        Last Active:{" "}
                        <strong
                          className={
                            eng.last_signal.decision === "BUY"
                              ? "text-[#10B981]"
                              : "text-[#F87171]"
                          }
                        >
                          {eng.last_signal.decision}
                        </strong>{" "}
                        ({eng.last_signal.confidence}%)
                      </span>
                      <span>{formatTs(eng.last_signal.timestamp)}</span>
                    </div>
                    {lv ? (
                      <div className="flex flex-wrap gap-x-3 gap-y-0.5 text-[#CBD5E1]">
                        <span>Entry: ${lv.entry.toFixed(2)}</span>
                        <span className="text-[#F87171]">SL: ${lv.sl.toFixed(2)}</span>
                        <span className="text-[#10B981]">
                          50% TP1: ${lv.partial_tp_50.toFixed(2)}
                        </span>
                        <span className="text-[#34D399]">
                          Full TP: ${lv.full_tp.toFixed(2)}
                        </span>
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : null}

      {/* Phone Alerts Configuration Panel */}
      <div className="bg-[#0C101B] border border-white/[0.06] rounded-2xl p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Smartphone className="w-5 h-5 text-[#10B981]" />
            <div>
              <h2 className="text-base font-semibold text-white">
                Phone Push Alerts (iOS & Android)
              </h2>
              <p className="text-xs text-[#8B95A5]">
                Only pings your phone on{" "}
                <strong className="text-white">BUY</strong> or{" "}
                <strong className="text-white">SELL</strong> — never spams on{" "}
                <span className="font-mono">NO TRADE</span>.
              </p>
            </div>
          </div>

          <label className="inline-flex items-center gap-2.5 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={alerts.enabled}
              onChange={(e) =>
                setAlerts((p) => ({ ...p, enabled: e.target.checked }))
              }
              className="w-4 h-4 accent-[#10B981]"
            />
            <span className="text-xs font-medium text-white">
              Enable Phone Alerts
            </span>
          </label>
        </div>

        {/* 30-Second Quick Setup Guide */}
        <div className="rounded-xl bg-[#10B981]/[0.06] border border-[#10B981]/20 p-4 text-xs text-[#CBD5E1] space-y-1.5">
          <div className="font-semibold text-[#10B981] flex items-center gap-1.5">
            <ShieldCheck className="w-4 h-4" />
            Fastest Setup (30 Seconds · Free · Zero API Keys via ntfy)
          </div>
          <ol className="list-decimal list-inside space-y-1 text-[#94A3B8]">
            <li>
              Install the free <strong className="text-white">ntfy</strong> app
              on your iPhone (App Store) or Android (Google Play).
            </li>
            <li>
              Tap <strong className="text-white">+</strong> in the app and
              subscribe to a private hard-to-guess topic name (e.g.{" "}
              <code className="text-[#10B981]">aurum-gold-daye-9482</code>).
            </li>
            <li>
              Paste that exact topic name below, click{" "}
              <strong className="text-white">Save Settings</strong>, then click{" "}
              <strong className="text-white">Send Test Alert</strong> — your
              phone will buzz in 2 seconds!
            </li>
          </ol>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* ntfy */}
          <div className="rounded-xl bg-[#111622] border border-white/[0.06] p-4 space-y-3">
            <label className="flex items-center justify-between text-xs font-semibold text-white">
              <span>1. ntfy Push (Recommended)</span>
              <input
                type="checkbox"
                checked={alerts.ntfyEnabled}
                onChange={(e) =>
                  setAlerts((p) => ({ ...p, ntfyEnabled: e.target.checked }))
                }
                className="accent-[#10B981]"
              />
            </label>
            <div className="space-y-1">
              <label className="text-[11px] text-[#8B95A5]">
                Private Topic Name
              </label>
              <input
                type="text"
                value={alerts.ntfyTopic}
                onChange={(e) =>
                  setAlerts((p) => ({ ...p, ntfyTopic: e.target.value }))
                }
                placeholder="e.g. aurum-gold-daye-9482"
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs font-mono text-white placeholder:text-[#475569]"
              />
            </div>
          </div>

          {/* Telegram */}
          <div className="rounded-xl bg-[#111622] border border-white/[0.06] p-4 space-y-3">
            <label className="flex items-center justify-between text-xs font-semibold text-white">
              <span>2. Telegram Bot (Optional)</span>
              <input
                type="checkbox"
                checked={alerts.telegramEnabled}
                onChange={(e) =>
                  setAlerts((p) => ({
                    ...p,
                    telegramEnabled: e.target.checked,
                  }))
                }
                className="accent-[#10B981]"
              />
            </label>
            <div className="space-y-2">
              <input
                type="password"
                value={telegramTokenInput}
                onChange={(e) => setTelegramTokenInput(e.target.value)}
                placeholder={
                  alerts.telegramBotTokenSet
                    ? "Bot Token saved (leave blank to keep)"
                    : "Bot Token from @BotFather"
                }
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs font-mono text-white placeholder:text-[#475569]"
              />
              <input
                type="text"
                value={alerts.telegramChatId}
                onChange={(e) =>
                  setAlerts((p) => ({ ...p, telegramChatId: e.target.value }))
                }
                placeholder="Chat ID (from @userinfobot)"
                className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs font-mono text-white placeholder:text-[#475569]"
              />
            </div>
          </div>

          {/* Webhook */}
          <div className="rounded-xl bg-[#111622] border border-white/[0.06] p-4 space-y-3">
            <label className="flex items-center justify-between text-xs font-semibold text-white">
              <span>3. Discord / Webhook (Optional)</span>
              <input
                type="checkbox"
                checked={alerts.webhookEnabled}
                onChange={(e) =>
                  setAlerts((p) => ({ ...p, webhookEnabled: e.target.checked }))
                }
                className="accent-[#10B981]"
              />
            </label>
            <input
              type="password"
              value={webhookUrlInput}
              onChange={(e) => setWebhookUrlInput(e.target.value)}
              placeholder={
                alerts.webhookUrlSet
                  ? "Webhook URL saved (leave blank to keep)"
                  : "https://discord.com/api/webhooks/..."
              }
              className="w-full px-3 py-2 rounded-lg bg-[#090D16] border border-white/[0.08] text-xs font-mono text-white placeholder:text-[#475569]"
            />
          </div>
        </div>

        {/* Which Engines Alert */}
        <div className="flex flex-wrap items-center gap-3 pt-1">
          <span className="text-xs text-[#8B95A5]">Alert on engines:</span>
          <label className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#10B981]/10 border border-[#10B981]/30 text-xs text-white cursor-pointer">
            <input
              type="checkbox"
              checked={alerts.enabledEngines.includes("live_1h_prob_alert")}
              onChange={() => toggleEngine("live_1h_prob_alert")}
              className="accent-[#10B981]"
            />
            <span>1H Live Prob (Up &gt; Flat &amp; Down / Vice Versa)</span>
          </label>
          {snapshot
            ? snapshot.engines.map((eng) => (
                <label
                  key={eng.id}
                  className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#111622] border border-white/[0.06] text-xs text-white cursor-pointer"
                >
                  <input
                    type="checkbox"
                    checked={alerts.enabledEngines.includes(eng.id)}
                    onChange={() => toggleEngine(eng.id)}
                    className="accent-[#10B981]"
                  />
                  <span>{eng.name}</span>
                </label>
              ))
            : null}
        </div>

        {/* Action Buttons + Feedback */}
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => void handleSaveAlerts()}
            disabled={savingAlerts}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#10B981] hover:bg-[#059669] text-xs font-semibold text-[#090D16] transition cursor-pointer disabled:opacity-50"
          >
            <CheckCircle2 className="w-3.5 h-3.5" />
            {savingAlerts ? "Saving..." : "Save Settings"}
          </button>

          <button
            type="button"
            onClick={() => void handleTestAlert()}
            disabled={testingAlerts}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#111622] hover:bg-white/[0.08] border border-white/[0.1] text-xs font-medium text-white transition cursor-pointer disabled:opacity-50"
          >
            <Send className="w-3.5 h-3.5 text-[#10B981]" />
            {testingAlerts ? "Sending..." : "Send Test Alert to Phone"}
          </button>

          <button
            type="button"
            onClick={() => void handleReplayLast()}
            disabled={testingAlerts}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#111622] hover:bg-white/[0.08] border border-[#10B981]/30 text-xs font-medium text-[#10B981] transition cursor-pointer disabled:opacity-50"
          >
            <BellRing className="w-3.5 h-3.5" />
            Replay Last Real Trade Alert
          </button>

          {alertFeedback ? (
            <span
              className={`text-xs font-medium ${
                alertFeedback.ok ? "text-[#10B981]" : "text-[#F87171]"
              }`}
            >
              {alertFeedback.message}
            </span>
          ) : null}
        </div>
      </div>

      {/* Recent Human-Review Feed */}
      {snapshot ? (
        <div className="bg-[#0C101B] border border-white/[0.06] rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">
              Recent Human-Review Candles
            </h2>
            <div className="inline-flex rounded-xl bg-[#111622] p-1 border border-white/[0.06]">
              {(["15m", "4h"] as const).map((tf) => (
                <button
                  key={tf}
                  type="button"
                  onClick={() => setFeedTf(tf)}
                  className={`px-3 py-1 rounded-lg text-xs font-mono font-medium cursor-pointer transition ${
                    feedTf === tf
                      ? "bg-[#10B981]/15 text-[#10B981]"
                      : "text-[#8B95A5] hover:text-white"
                  }`}
                >
                  {tf.toUpperCase()}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs font-mono">
              <thead>
                <tr className="border-b border-white/[0.06] text-[#64748B] text-[11px]">
                  <th className="py-2 pr-4">Timestamp</th>
                  <th className="py-2 pr-4">Price</th>
                  <th className="py-2 pr-4">P(Down)</th>
                  <th className="py-2 pr-4">P(Flat)</th>
                  <th className="py-2 pr-4">P(Up)</th>
                  <th className="py-2 pr-4">Regime</th>
                  <th className="py-2">Decision</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.04]">
                {(feedTf === "15m"
                  ? snapshot.recent_15m
                  : snapshot.recent_4h
                ).map((row) => {
                  const st = decisionStyles(row.decision);
                  return (
                    <tr key={row.timestamp} className="hover:bg-white/[0.02]">
                      <td className="py-2.5 pr-4 text-[#94A3B8]">
                        {formatTs(row.timestamp)}
                      </td>
                      <td className="py-2.5 pr-4 text-white font-semibold">
                        ${row.price_now.toFixed(2)}
                      </td>
                      <td className="py-2.5 pr-4 text-[#F87171]">
                        {row.p_down.toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-4 text-[#94A3B8]">
                        {row.p_flat.toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-4 text-[#10B981]">
                        {row.p_up.toFixed(1)}%
                      </td>
                      <td className="py-2.5 pr-4">
                        <span
                          className={
                            row.regime_ok
                              ? "text-[#10B981]"
                              : "text-[#64748B]"
                          }
                        >
                          {row.regime_ok ? "OK" : "CHOP"}
                        </span>
                      </td>
                      <td className="py-2.5">
                        <span
                          className={`inline-flex px-2.5 py-0.5 rounded-lg border text-[11px] font-semibold ${st.pill}`}
                        >
                          {row.decision}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </div>
  );
}
