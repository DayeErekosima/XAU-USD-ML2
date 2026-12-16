import { useCallback, useEffect, useState } from "react";
import { CalendarClock, CheckCircle2, Cpu, Play, RefreshCw, RotateCcw, Sparkles } from "lucide-react";

interface ModelRow {
  id: string;
  horizon: "15min" | "1h" | "1d";
  model_key: string;
  version: string;
  status: string;
  is_champion: boolean;
  train_start: string;
  train_end: string;
  oos_metrics: {
    directional_accuracy?: number;
    balanced_accuracy?: number;
    log_loss?: number;
    brier_score?: number;
    mae_usd?: number;
    rmse_usd?: number;
  };
  feature_importance?: Array<{ feature: string; importance: number }> | null;
  created_at: string;
}

interface RetrainRun {
  id: string;
  trigger_source: string;
  horizons: string;
  status: "RUNNING" | "PROMOTED" | "KEPT_CHAMPION" | "FAILED";
  started_at: string;
  completed_at: string | null;
  summary?: {
    version?: string;
    horizons?: Record<
      string,
      {
        champion_log_loss: number | null;
        challenger_log_loss: number;
        challenger_dir_acc: number;
        promoted: boolean;
      }
    >;
  } | null;
  error_message?: string | null;
}

interface RetrainStatus {
  running: boolean;
  schedule: { enabled: boolean; cadence: string; next_run_utc: string };
  champions: {
    last_reload: string | null;
    horizons: Record<
      string,
      {
        status: string;
        version: string;
        members: string[];
        weights: Record<string, number>;
        conformal_q80_usd: number;
      }
    >;
  };
  runs: RetrainRun[];
}

interface LiveStats {
  horizons?: Record<
    string,
    {
      evaluated_24h?: number;
      accuracy_24h_pct?: number | null;
      evaluated_7d?: number;
      accuracy_7d_pct?: number | null;
      evaluated_30d?: number;
      accuracy_30d_pct?: number | null;
      mae_30d_usd?: number | null;
    }
  >;
}

export function ModelPerformancePage() {
  const [models, setModels] = useState<ModelRow[]>([]);
  const [retrainStatus, setRetrainStatus] = useState<RetrainStatus | null>(null);
  const [liveStats, setLiveStats] = useState<LiveStats | null>(null);
  const [triggering, setTriggering] = useState(false);
  const [reloading, setReloading] = useState(false);
  const [banner, setBanner] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [mRes, rRes, sRes] = await Promise.all([
        fetch("/api/predictions/models"),
        fetch("/api/retrain/status"),
        fetch("/api/predictions/stats"),
      ]);
      const [mBody, rBody, sBody] = await Promise.all([mRes.json(), rRes.json(), sRes.json()]);
      if (mBody?.ok && Array.isArray(mBody.data?.models)) setModels(mBody.data.models);
      if (rBody?.ok && rBody.data) setRetrainStatus(rBody.data);
      if (sBody?.ok && sBody.data) setLiveStats(sBody.data);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void loadAll();
    const id = setInterval(() => void loadAll(), 15_000);
    return () => clearInterval(id);
  }, [loadAll]);

  const handleTriggerRetrain = async () => {
    setTriggering(true);
    setBanner(null);
    try {
      const res = await fetch("/api/retrain/trigger?horizons=1d,1h&source=manual_ui", {
        method: "POST",
      });
      const body = await res.json();
      setBanner(body?.data?.message ?? "Challenger retrain triggered.");
      await loadAll();
    } catch (err) {
      setBanner(err instanceof Error ? err.message : "Failed to trigger retrain.");
    } finally {
      setTriggering(false);
    }
  };

  const handleHotReload = async () => {
    setReloading(true);
    setBanner(null);
    try {
      const res = await fetch("/api/models/reload", { method: "POST" });
      const body = await res.json();
      const reloaded = body?.data?.reloaded?.join(", ") || "none";
      setBanner(`Hot-reloaded champion ensembles: ${reloaded}.`);
      await loadAll();
    } catch {
      setBanner("Hot-reload failed.");
    } finally {
      setReloading(false);
    }
  };

  const champions = models.filter((m) => m.is_champion);
  const lgbm1h = champions.find((m) => m.horizon === "1h" && m.model_key === "lgbm");
  const topFeatures = (lgbm1h?.feature_importance ?? []).slice(0, 10);
  const maxImp = Math.max(...topFeatures.map((f) => f.importance), 1);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-xl font-semibold tracking-tight text-white">
            Model Performance &amp; Daily Retrainer
          </h1>
          <p className="text-sm text-[#A0A7B4] max-w-2xl">
            Walk-forward out-of-sample metrics for Option A champions (TCN-GRU + LightGBM),
            live evaluated accuracy, and automated 17:05 NY daily challenger retraining.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleHotReload}
            disabled={reloading}
            className="flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#1B2230] px-3 py-2 text-xs font-medium text-white hover:border-[#D4AF37]/50 transition cursor-pointer"
          >
            <RotateCcw className={`h-3.5 w-3.5 ${reloading ? "animate-spin" : ""}`} />
            Hot-Reload
          </button>
          <button
            type="button"
            onClick={handleTriggerRetrain}
            disabled={triggering || retrainStatus?.running}
            className="flex items-center gap-1.5 rounded-lg bg-[#D4AF37] px-3.5 py-2 text-xs font-semibold text-[#0B0E14] hover:bg-[#e5c24b] disabled:opacity-60 transition cursor-pointer"
          >
            {triggering || retrainStatus?.running ? (
              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
            {retrainStatus?.running ? "Retraining Active..." : "Run Challenger Retrain"}
          </button>
        </div>
      </div>

      {banner && (
        <div className="rounded-lg border border-[#D4AF37]/40 bg-[#D4AF37]/10 px-3.5 py-2 text-xs text-[#D4AF37]">
          {banner}
        </div>
      )}

      {/* Daily Schedule Banner */}
      <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="rounded-lg bg-[#D4AF37]/15 p-2.5 text-[#D4AF37]">
            <CalendarClock className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-medium text-white">
              Automated Daily Challenger Schedule —{" "}
              <span className="text-[#00C087]">ACTIVE</span>
            </div>
            <div className="text-xs text-[#A0A7B4]">
              {retrainStatus?.schedule.cadence ?? "Daily Mon–Fri at 17:05 America/New_York (post-rollover)"} ·
              Promotes only when challenger OOS log-loss matches or beats the live Champion.
            </div>
          </div>
        </div>
        <div className="font-mono text-xs text-right">
          <div className="text-[#A0A7B4]">Next Scheduled Run (UTC)</div>
          <div className="text-[#D4AF37]">
            {retrainStatus?.schedule.next_run_utc?.replace("T", " ").slice(0, 16) ?? "—"} UTC
          </div>
        </div>
      </div>

      {/* Champion Ensembles Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {(["1h", "1d"] as const).map((h) => {
          const ens = retrainStatus?.champions.horizons?.[h];
          const hModels = champions.filter((m) => m.horizon === h);
          const stat = liveStats?.horizons?.[h];
          return (
            <div key={h} className="rounded-xl border border-white/10 bg-[#1B2230] p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Cpu className="h-4 w-4 text-[#D4AF37]" />
                  <span className="text-sm font-semibold text-white uppercase">{h} Champion</span>
                </div>
                <span className="rounded bg-[#00C087]/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-[#00C087]">
                  {ens?.status ?? "NOT_TRAINED"}
                </span>
              </div>

              <div className="font-mono text-xs text-[#A0A7B4]">
                Version: <span className="text-white">{ens?.version ?? "—"}</span> · q80:{" "}
                <span className="text-white">±${ens?.conformal_q80_usd?.toFixed(2) ?? "—"}</span>
              </div>

              {/* Member weights */}
              <div className="space-y-1.5">
                {hModels.map((m) => (
                  <div
                    key={m.id}
                    className="rounded-lg border border-white/5 bg-[#151A23] px-3 py-2 font-mono text-xs"
                  >
                    <div className="flex justify-between text-white">
                      <span className="uppercase">{m.model_key}</span>
                      <span className="text-[#D4AF37]">
                        wt {((ens?.weights?.[m.model_key] ?? 1) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-1 flex justify-between text-[11px] text-[#A0A7B4]">
                      <span>Dir {((m.oos_metrics.directional_accuracy ?? 0) * 100).toFixed(1)}%</span>
                      <span>LL {m.oos_metrics.log_loss?.toFixed(4) ?? "—"}</span>
                      <span>MAE ${m.oos_metrics.mae_usd?.toFixed(2) ?? "—"}</span>
                    </div>
                  </div>
                ))}
              </div>

              {/* Live evaluated */}
              {h !== "1d" && (
                <div className="border-t border-white/5 pt-2 font-mono text-[11px] text-[#A0A7B4] flex justify-between">
                  <span>Live Evaluated (30d): {stat?.evaluated_30d ?? 0}</span>
                  <span className="text-white">
                    {stat?.accuracy_30d_pct != null ? `${stat.accuracy_30d_pct}% acc` : "Awaiting closes"}
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Feature Importance + Retrain Audit */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-medium text-white">
            <Sparkles className="h-4 w-4 text-[#D4AF37]" />
            Top 10 Features — 1H LightGBM Champion
          </div>
          {topFeatures.length === 0 ? (
            <div className="text-xs text-[#A0A7B4]">No feature importance recorded yet.</div>
          ) : (
            <div className="space-y-2">
              {topFeatures.map((f) => (
                <div key={f.feature} className="space-y-1">
                  <div className="flex justify-between font-mono text-xs">
                    <span className="text-[#E6EAF2]">{f.feature}</span>
                    <span className="text-[#A0A7B4]">{f.importance}</span>
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-white/5 overflow-hidden">
                    <div
                      className="h-full rounded-full bg-[#D4AF37]"
                      style={{ width: `${Math.max(4, (f.importance / maxImp) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
          <div className="mb-3 flex items-center gap-2 text-sm font-medium text-white">
            <CheckCircle2 className="h-4 w-4 text-[#00C087]" />
            Retrain &amp; Promotion Audit Log
          </div>
          {!retrainStatus?.runs?.length ? (
            <div className="py-6 text-center text-xs text-[#A0A7B4]">
              No scheduled or manual challenger retrains logged yet. The first automatic run is
              scheduled for 17:05 NY, or click <span className="text-[#D4AF37]">Run Challenger Retrain</span> above.
            </div>
          ) : (
            <div className="space-y-2">
              {retrainStatus.runs.map((run) => (
                <div
                  key={run.id}
                  className="rounded-lg border border-white/5 bg-[#151A23] p-3 font-mono text-xs space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-white">{run.trigger_source}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        run.status === "PROMOTED"
                          ? "bg-[#00C087]/15 text-[#00C087]"
                          : run.status === "FAILED"
                            ? "bg-[#F6465D]/15 text-[#F6465D]"
                            : "bg-[#D4AF37]/15 text-[#D4AF37]"
                      }`}
                    >
                      {run.status}
                    </span>
                  </div>
                  <div className="text-[11px] text-[#A0A7B4]">
                    {run.started_at.replace("T", " ").slice(0, 16)} UTC · Horizons: {run.horizons}
                  </div>
                  {run.error_message && (
                    <div className="text-[11px] text-[#F6465D] truncate">{run.error_message}</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
