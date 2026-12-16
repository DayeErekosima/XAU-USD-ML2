import { useCallback, useEffect, useState } from "react";
import { BrainCircuit, CheckCircle2, RefreshCw, XCircle } from "lucide-react";
import type { Horizon } from "../../shared/contracts.ts";
import { CONFIDENCE_DISCLAIMER_TEXT } from "../../shared/constants.ts";
import type { LivePredictionRecord } from "../hooks/useLivePrediction.ts";

interface PredictionsStats {
  horizon: Horizon;
  window: string;
  matured_count: number;
  correct: number;
  incorrect: number;
  neutral: number;
  directional_accuracy: number | null;
  mae_usd: number | null;
  sufficient_sample: boolean;
}

export function PredictionsPage({ gatewayBaseUrl = "" }: { gatewayBaseUrl?: string }) {
  const horizon: Horizon = "15min";
  const [latest, setLatest] = useState<LivePredictionRecord | null>(null);
  const [history, setHistory] = useState<LivePredictionRecord[]>([]);
  const [stats, setStats] = useState<PredictionsStats | null>(null);
  const [loading, setLoading] = useState(false);

  const cleanBase = gatewayBaseUrl.replace(/\/+$/, "");

  const loadAll = useCallback(
    async (triggerRun = false) => {
      setLoading(true);
      try {
        if (triggerRun) {
          await fetch(`${cleanBase}/api/predictions/run?horizon=both`, { method: "POST" }).catch(() => undefined);
        }
        const [rLatest, rHist, rStats] = await Promise.all([
          fetch(`${cleanBase}/api/predictions/latest?horizon=${horizon}`).then((r) => r.json()).catch(() => null),
          fetch(`${cleanBase}/api/predictions/history?horizon=${horizon}&limit=40`).then((r) => r.json()).catch(() => null),
          fetch(`${cleanBase}/api/predictions/stats?horizon=${horizon}&window=7d`).then((r) => r.json()).catch(() => null),
        ]);
        if (rLatest?.ok) setLatest(rLatest.data);
        if (rHist?.ok) setHistory(rHist.data?.predictions ?? []);
        if (rStats?.ok) setStats(rStats.data);
      } finally {
        setLoading(false);
      }
    },
    [cleanBase, horizon]
  );

  useEffect(() => {
    void loadAll(false);
  }, [loadAll]);

  const pUp = latest ? (latest.p_up ?? latest.probabilities?.up ?? 0) * 100 : 0;
  const pNeut = latest ? (latest.p_neutral ?? latest.probabilities?.neutral ?? 0) * 100 : 0;
  const pDown = latest ? (latest.p_down ?? latest.probabilities?.down ?? 0) * 100 : 0;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold text-white flex items-center gap-2">
            <BrainCircuit className="w-5 h-5 text-[#D4AF37]" />
            AI Predictions &amp; Evaluation Ledger
          </h1>
          <p className="text-xs text-[#A0A7B4] mt-0.5">
            Two-Stage Institutional Engine (`1H TCN-GRU + LightGBM` ML Bias · `1D LightGBM` Macro · `15m` Sniper Execution).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span className="px-3 py-1.5 rounded-md text-xs font-mono font-medium border bg-[#D4AF37]/15 border-[#D4AF37]/60 text-[#D4AF37]">
            1H ML Bias → 15m Sniper
          </span>
          <button
            type="button"
            onClick={() => void loadAll(true)}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#1B2230] border border-[#2A3447] text-white hover:border-[#D4AF37]/60 cursor-pointer disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Run &amp; Evaluate
          </button>
        </div>
      </div>

      {/* Latest Live Prediction & Signal Filter Gates */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-xs uppercase tracking-wider text-[#A0A7B4] font-mono">
              Active {horizon === "15min" ? "15-Minute" : "1-Hour"} Forecast
            </span>
            <span
              className={`px-2.5 py-0.5 rounded text-xs font-mono font-semibold ${
                latest?.decision === "BUY"
                  ? "bg-[#00C087]/15 text-[#00C087]"
                  : latest?.decision === "SELL"
                    ? "bg-[#F6465D]/15 text-[#F6465D]"
                    : "bg-[#252E3F] text-[#A0A7B4]"
              }`}
            >
              {latest ? `${latest.decision} (${latest.direction})` : "LOADING"}
            </span>
          </div>

          {latest ? (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
                <div className="bg-[#151A23] rounded p-3">
                  <div className="text-[#A0A7B4]">Ref Price</div>
                  <div className="text-white text-sm font-semibold tabular-nums mt-1">
                    ${latest.reference_price.toFixed(2)}
                  </div>
                </div>
                <div className="bg-[#151A23] rounded p-3">
                  <div className="text-[#A0A7B4]">Predicted Close</div>
                  <div className="text-[#D4AF37] text-sm font-semibold tabular-nums mt-1">
                    ${latest.predicted_close.toFixed(2)}
                  </div>
                </div>
                <div className="bg-[#151A23] rounded p-3">
                  <div className="text-[#A0A7B4]">80% Conformal Cone</div>
                  <div className="text-white text-xs font-semibold tabular-nums mt-1">
                    ${(latest.interval_low ?? latest.interval_80?.low ?? 0).toFixed(2)} – $
                    {(latest.interval_high ?? latest.interval_80?.high ?? 0).toFixed(2)}
                  </div>
                </div>
                <div className="bg-[#151A23] rounded p-3">
                  <div className="text-[#A0A7B4]">Confidence</div>
                  <div className="text-white text-sm font-semibold tabular-nums mt-1">
                    {latest.confidence_score.toFixed(1)}/100
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-[11px] font-mono text-[#A0A7B4]">
                  <span className="text-[#00C087]">UP {pUp.toFixed(1)}%</span>
                  <span>NEUTRAL {pNeut.toFixed(1)}%</span>
                  <span className="text-[#F6465D]">DOWN {pDown.toFixed(1)}%</span>
                </div>
                <div className="h-2.5 rounded-full overflow-hidden flex bg-[#151A23]">
                  <div style={{ width: `${pUp}%` }} className="bg-[#00C087]" />
                  <div style={{ width: `${pNeut}%` }} className="bg-[#4B5563]" />
                  <div style={{ width: `${pDown}%` }} className="bg-[#F6465D]" />
                </div>
                <p className="text-[10px] text-[#A0A7B4]">{CONFIDENCE_DISCLAIMER_TEXT}</p>
              </div>

              {latest.per_model ? (
                <div className="border-t border-[#252E3F] pt-3">
                  <div className="text-[11px] font-mono uppercase text-[#A0A7B4] mb-2">
                    Ensemble Members (Disagreement: {(latest.disagreement ?? 0).toFixed(4)})
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs font-mono">
                    {Object.entries(latest.per_model).map(([k, m]) => (
                      <div key={k} className="bg-[#151A23] rounded p-2.5 flex items-center justify-between">
                        <div>
                          <div className="text-white font-semibold uppercase">{k}</div>
                          <div className="text-[10px] text-[#A0A7B4]">Weight {(m.weight * 100).toFixed(1)}%</div>
                        </div>
                        <div className="text-right tabular-nums text-[11px]">
                          <div className="text-[#00C087]">↑ {(m.probabilities.up * 100).toFixed(1)}%</div>
                          <div className="text-[#F6465D]">↓ {(m.probabilities.down * 100).toFixed(1)}%</div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : null}
            </>
          ) : (
            <p className="text-xs text-[#A0A7B4]">No persisted forecast yet — click Run &amp; Evaluate.</p>
          )}
        </div>

        {/* Signal Filter Gates & Live 7d Stats */}
        <div className="lg:col-span-5 space-y-5">
          <div className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 space-y-2.5">
            <div className="text-xs uppercase tracking-wider text-[#A0A7B4] font-mono">
              Signal Filter Gates
            </div>
            {(latest?.gates ?? []).map((g) => (
              <div key={g.name} className="flex items-start justify-between gap-2 text-xs bg-[#151A23] rounded px-3 py-2">
                <div className="min-w-0">
                  <div className="text-white font-mono text-[11px]">{g.name}</div>
                  <div className="text-[11px] text-[#A0A7B4]">{g.reason}</div>
                </div>
                {g.passed ? (
                  <CheckCircle2 className="w-4 h-4 text-[#00C087] shrink-0 mt-0.5" />
                ) : (
                  <XCircle className="w-4 h-4 text-[#F6465D] shrink-0 mt-0.5" />
                )}
              </div>
            ))}
          </div>

          <div className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5">
            <div className="text-xs uppercase tracking-wider text-[#A0A7B4] font-mono mb-3">
              Live Matured Performance (7d)
            </div>
            <div className="grid grid-cols-3 gap-2 text-xs font-mono">
              <div className="bg-[#151A23] rounded p-2.5">
                <div className="text-[#A0A7B4]">Matured</div>
                <div className="text-white font-semibold mt-0.5">{stats?.matured_count ?? 0}</div>
              </div>
              <div className="bg-[#151A23] rounded p-2.5">
                <div className="text-[#A0A7B4]">Dir Acc</div>
                <div className="text-white font-semibold mt-0.5">
                  {stats?.directional_accuracy != null ? `${(stats.directional_accuracy * 100).toFixed(1)}%` : "—"}
                </div>
              </div>
              <div className="bg-[#151A23] rounded p-2.5">
                <div className="text-[#A0A7B4]">Price MAE</div>
                <div className="text-white font-semibold mt-0.5">
                  {stats?.mae_usd != null ? `$${stats.mae_usd.toFixed(2)}` : "—"}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Persisted Prediction History Ledger */}
      <div className="bg-[#1B2230] border border-[#252E3F] rounded-lg overflow-hidden">
        <div className="px-5 py-3 border-b border-[#252E3F] text-xs font-mono uppercase text-[#A0A7B4]">
          Persisted {horizon} Prediction History ({history.length})
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono text-left">
            <thead className="bg-[#151A23] text-[#A0A7B4]">
              <tr>
                <th className="px-4 py-2.5">Target Candle (UTC)</th>
                <th className="px-4 py-2.5">Decision</th>
                <th className="px-4 py-2.5">Ref → Pred</th>
                <th className="px-4 py-2.5">Actual</th>
                <th className="px-4 py-2.5">Conf</th>
                <th className="px-4 py-2.5">Status / Outcome</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#252E3F]">
              {history.map((row, i) => (
                <tr key={row.id ?? i} className="hover:bg-[#151A23]/60">
                  <td className="px-4 py-2 text-[#A0A7B4]">
                    {(row.target_candle_ts ?? "").replace("T", " ").slice(0, 16)}
                  </td>
                  <td className="px-4 py-2 text-white">{row.decision} ({row.direction})</td>
                  <td className="px-4 py-2 tabular-nums text-white">
                    ${row.reference_price.toFixed(2)} → ${row.predicted_close.toFixed(2)}
                  </td>
                  <td className="px-4 py-2 tabular-nums text-[#A0A7B4]">
                    {row.actual_close != null ? `$${row.actual_close.toFixed(2)}` : "Pending"}
                  </td>
                  <td className="px-4 py-2 tabular-nums text-white">{row.confidence_score.toFixed(1)}</td>
                  <td className="px-4 py-2 text-[#D4AF37]">{row.outcome ?? row.status}</td>
                </tr>
              ))}
              {history.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-center text-[#A0A7B4]">
                    No stored predictions yet.
                  </td>
                </tr>
              ) : null}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
