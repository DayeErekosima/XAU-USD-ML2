import { useCallback, useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Play, RefreshCw, ShieldAlert, TrendingUp } from "lucide-react";

interface BacktestMetrics {
  bars_evaluated: number;
  window_start: string;
  window_end: string;
  total_trades: number;
  winning_trades: number;
  losing_trades: number;
  win_rate_pct: number;
  net_pnl_usd: number;
  net_return_pct: number;
  final_equity_usd: number;
  max_drawdown_pct: number;
  profit_factor: number;
  expectancy_usd: number;
  sharpe_ratio: number;
  abstention_rate_pct: number;
  total_costs_usd: number;
  ml_directional_accuracy_pct: number;
  ml_balanced_accuracy_pct: number;
  ml_log_loss: number;
  ml_brier_score: number;
  ml_mae_usd: number;
  ml_rmse_usd: number;
}

interface BacktestRun {
  id: string;
  horizon: "15min" | "1h";
  days: number;
  min_directional_prob: number;
  min_expected_move_usd: number;
  initial_balance_usd: number;
  risk_per_trade_pct: number;
  model_version: string;
  spread_is_assumed: boolean;
  metrics: BacktestMetrics;
  baselines: Record<string, { directional_accuracy?: number; log_loss?: number }>;
  regime_breakdown: Array<{
    regime: string;
    bars: number;
    trades: number;
    win_rate_pct: number;
    net_pnl_usd: number;
  }>;
  equity_curve: Array<{ timestamp: string; equity: number; drawdown_pct: number }>;
  trades_sample: Array<{
    timestamp: string;
    direction: "BUY" | "SELL";
    entry_price: number;
    exit_price: number;
    stop_loss: number;
    take_profit: number;
    lots: number;
    exit_reason: string;
    regime: string;
    confidence_score: number;
    expected_move_usd: number;
    net_pnl_usd: number;
    cost_usd: number;
    equity_after: number;
  }>;
  created_at: string;
}

export function BacktestingPage() {
  const [horizon, setHorizon] = useState<"15min" | "1h">("15min");
  const [days, setDays] = useState(30);
  const [minOddsPct, setMinOddsPct] = useState(56);
  const [minMoveUsd, setMinMoveUsd] = useState(0);
  const [balanceUsd, setBalanceUsd] = useState(10000);
  const [riskPct, setRiskPct] = useState(3);

  const [activeRun, setActiveRun] = useState<BacktestRun | null>(null);
  const [history, setHistory] = useState<BacktestRun[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadHistory = useCallback(async () => {
    try {
      const res = await fetch("/api/backtest/history?limit=15");
      const body = await res.json();
      if (body?.ok && Array.isArray(body.data?.runs)) {
        setHistory(body.data.runs);
        setActiveRun((prev) => prev ?? body.data.runs[0] ?? null);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const runBacktest = async () => {
    setRunning(true);
    setError(null);
    try {
      const qs = new URLSearchParams({
        horizon,
        days: String(days),
        min_directional_prob: String(minOddsPct / 100),
        min_expected_move_usd: String(minMoveUsd),
        initial_balance_usd: String(balanceUsd),
        risk_per_trade_pct: String(riskPct),
      });
      const res = await fetch(`/api/backtest/run?${qs.toString()}`, { method: "POST" });
      const body = await res.json();
      if (!res.ok || !body?.ok) {
        setError(body?.error?.message ?? "Backtest failed.");
        return;
      }
      setActiveRun(body.data as BacktestRun);
      await loadHistory();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Network error running backtest.");
    } finally {
      setRunning(false);
    }
  };

  const m = activeRun?.metrics;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-xl font-semibold tracking-tight text-white">
            Backtesting Engine
          </h1>
          <p className="text-sm text-[#A0A7B4] max-w-2xl">
            Chronological, zero-lookahead simulation for XAU/USD using the active Option A
            ensemble (TCN-GRU + LightGBM), structural SL/TP, and explicit spread + slippage costs.
          </p>
        </div>
        {activeRun && (
          <span className="font-mono text-xs text-[#D4AF37]">
            Champion {activeRun.model_version} · {activeRun.horizon}
          </span>
        )}
      </div>

      {/* Controls */}
      <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-7 gap-3 items-end">
          <label className="space-y-1">
            <span className="block text-[11px] uppercase tracking-wider text-[#A0A7B4]">Horizon</span>
            <select
              value={horizon}
              onChange={(e) => setHorizon(e.target.value as "15min" | "1h")}
              className="w-full rounded-lg border border-white/10 bg-[#151A23] px-2.5 py-2 text-xs font-mono text-white"
            >
              <option value="15min">1H Bias → 15m Sniper</option>
              <option value="1h">1H Standalone</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] uppercase tracking-wider text-[#A0A7B4]">Window</span>
            <select
              value={days}
              onChange={(e) => setDays(Number(e.target.value))}
              className="w-full rounded-lg border border-white/10 bg-[#151A23] px-2.5 py-2 text-xs font-mono text-white"
            >
              <option value={14}>14 Days (Dec OOS)</option>
              <option value={30}>30 Days</option>
              <option value={60}>60 Days (Walk-Forward)</option>
              <option value={90}>90 Days (Walk-Forward)</option>
              <option value={150}>150 Days (Walk-Forward)</option>
              <option value={180}>180 Days (Walk-Forward)</option>
            </select>
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] uppercase tracking-wider text-[#A0A7B4]">Min Odds %</span>
            <input
              type="number"
              min={50}
              max={85}
              step={1}
              value={minOddsPct}
              onChange={(e) => setMinOddsPct(Number(e.target.value))}
              className="w-full rounded-lg border border-white/10 bg-[#151A23] px-2.5 py-2 text-xs font-mono text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] uppercase tracking-wider text-[#A0A7B4]">Min Move ($)</span>
            <input
              type="number"
              min={0}
              max={25}
              step={0.05}
              value={minMoveUsd}
              onChange={(e) => setMinMoveUsd(Number(e.target.value))}
              className="w-full rounded-lg border border-white/10 bg-[#151A23] px-2.5 py-2 text-xs font-mono text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] uppercase tracking-wider text-[#A0A7B4]">Balance ($)</span>
            <input
              type="number"
              min={500}
              step={500}
              value={balanceUsd}
              onChange={(e) => setBalanceUsd(Number(e.target.value))}
              className="w-full rounded-lg border border-white/10 bg-[#151A23] px-2.5 py-2 text-xs font-mono text-white"
            />
          </label>

          <label className="space-y-1">
            <span className="block text-[11px] uppercase tracking-wider text-[#A0A7B4]">Max Risk %</span>
            <input
              type="number"
              min={0.5}
              max={10}
              step={0.5}
              value={riskPct}
              onChange={(e) => setRiskPct(Number(e.target.value))}
              className="w-full rounded-lg border border-white/10 bg-[#151A23] px-2.5 py-2 text-xs font-mono text-white"
            />
          </label>

          <button
            type="button"
            onClick={runBacktest}
            disabled={running}
            className="flex items-center justify-center gap-2 rounded-lg bg-[#D4AF37] px-3 py-2 text-xs font-semibold text-[#0B0E14] hover:bg-[#e5c24b] disabled:opacity-60 transition cursor-pointer"
          >
            {running ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {running ? "Simulating..." : "Run Backtest"}
          </button>
        </div>

        {error && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-[#F6465D]/40 bg-[#F6465D]/10 px-3 py-2 text-xs text-[#F6465D]">
            <ShieldAlert className="h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {!activeRun || !m ? (
        <div className="rounded-xl border border-white/10 bg-[#1B2230] p-8 text-center text-sm text-[#A0A7B4]">
          No backtest run selected yet. Configure parameters above and click{" "}
          <span className="text-[#D4AF37] font-medium">Run Backtest</span> to simulate real XAU/USD history.
        </div>
      ) : (
        <>
          {/* KPI Strip */}
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#A0A7B4]">Net P&amp;L</div>
              <div
                className={`mt-1 font-mono text-lg font-semibold ${
                  m.net_pnl_usd >= 0 ? "text-[#00C087]" : "text-[#F6465D]"
                }`}
              >
                {m.net_pnl_usd >= 0 ? "+" : ""}${m.net_pnl_usd.toLocaleString(undefined, { minimumFractionDigits: 2 })}
              </div>
              <div className="text-[11px] font-mono text-[#A0A7B4]">
                {m.net_return_pct >= 0 ? "+" : ""}{m.net_return_pct}% return
              </div>
            </div>

            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#A0A7B4]">Win Rate</div>
              <div className="mt-1 font-mono text-lg font-semibold text-white">
                {m.win_rate_pct}%
              </div>
              <div className="text-[11px] font-mono text-[#A0A7B4]">
                {m.winning_trades}W / {m.losing_trades}L ({m.total_trades} trades)
              </div>
            </div>

            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#A0A7B4]">Profit Factor</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#D4AF37]">
                {m.profit_factor.toFixed(2)}
              </div>
              <div className="text-[11px] font-mono text-[#A0A7B4]">
                Exp ${m.expectancy_usd >= 0 ? "+" : ""}{m.expectancy_usd}/trade
              </div>
            </div>

            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#A0A7B4]">Max Drawdown</div>
              <div className="mt-1 font-mono text-lg font-semibold text-[#F6465D]">
                -{m.max_drawdown_pct}%
              </div>
              <div className="text-[11px] font-mono text-[#A0A7B4]">
                Sharpe {m.sharpe_ratio}
              </div>
            </div>

            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#A0A7B4]">ML Dir. Acc</div>
              <div className="mt-1 font-mono text-lg font-semibold text-white">
                {m.ml_directional_accuracy_pct}%
              </div>
              <div className="text-[11px] font-mono text-[#A0A7B4]">
                MAE ${m.ml_mae_usd} · LL {m.ml_log_loss}
              </div>
            </div>

            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[#A0A7B4]">NO_TRADE Rate</div>
              <div className="mt-1 font-mono text-lg font-semibold text-white">
                {m.abstention_rate_pct}%
              </div>
              <div className="text-[11px] font-mono text-[#A0A7B4]">
                Costs ${m.total_costs_usd.toFixed(0)}{activeRun.spread_is_assumed ? " (assumed)" : ""}
              </div>
            </div>
          </div>

          {/* Equity Curve & Drawdown */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="lg:col-span-2 rounded-xl border border-white/10 bg-[#1B2230] p-4">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2 text-sm font-medium text-white">
                  <TrendingUp className="h-4 w-4 text-[#D4AF37]" />
                  Equity Curve ({m.bars_evaluated.toLocaleString()} {activeRun.horizon} bars)
                </div>
                <span className="font-mono text-[11px] text-[#A0A7B4]">
                  {m.window_start.slice(0, 10)} → {m.window_end.slice(0, 10)}
                </span>
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={activeRun.equity_curve}>
                    <defs>
                      <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#D4AF37" stopOpacity={0.35} />
                        <stop offset="95%" stopColor="#D4AF37" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                    <XAxis
                      dataKey="timestamp"
                      tickFormatter={(v: string) => v.slice(5, 10)}
                      stroke="#A0A7B4"
                      fontSize={11}
                    />
                    <YAxis
                      stroke="#A0A7B4"
                      fontSize={11}
                      domain={["auto", "auto"]}
                      tickFormatter={(v: number) => `$${v.toLocaleString()}`}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#151A23",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                      formatter={(val: unknown) => [`$${Number(val).toLocaleString()}`, "Equity"]}
                    />
                    <Area
                      type="monotone"
                      dataKey="equity"
                      stroke="#D4AF37"
                      strokeWidth={2}
                      fill="url(#eqGrad)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* AI vs Baselines + Regime Breakdown */}
            <div className="space-y-4">
              <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
                <div className="mb-2 flex items-center gap-2 text-sm font-medium text-white">
                  <Activity className="h-4 w-4 text-[#00C087]" />
                  AI vs. Simple Baselines
                </div>
                <div className="space-y-2 text-xs font-mono">
                  <div className="flex justify-between border-b border-white/5 pb-1.5">
                    <span className="text-[#D4AF37]">Option A Ensemble</span>
                    <span className="text-white">{m.ml_directional_accuracy_pct}% dir · LL {m.ml_log_loss}</span>
                  </div>
                  <div className="flex justify-between border-b border-white/5 pb-1.5">
                    <span className="text-[#A0A7B4]">Prev Candle Baseline</span>
                    <span className="text-[#A0A7B4]">
                      {((activeRun.baselines?.prev_candle?.directional_accuracy ?? 0) * 100).toFixed(2)}% dir
                    </span>
                  </div>
                  <div className="flex justify-between border-b border-white/5 pb-1.5">
                    <span className="text-[#A0A7B4]">EMA Crossover</span>
                    <span className="text-[#A0A7B4]">
                      {((activeRun.baselines?.ema_crossover?.directional_accuracy ?? 0) * 100).toFixed(2)}% dir
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#A0A7B4]">Prior Log-Loss</span>
                    <span className="text-[#A0A7B4]">
                      {activeRun.baselines?.train_prior?.log_loss ?? "—"}
                    </span>
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
                <div className="mb-2 text-sm font-medium text-white">Regime Attribution</div>
                <div className="space-y-1.5 text-xs font-mono">
                  {activeRun.regime_breakdown.map((r) => (
                    <div key={r.regime} className="flex items-center justify-between border-b border-white/5 pb-1">
                      <span className="text-[#A0A7B4] truncate max-w-[130px]">{r.regime}</span>
                      <span className="text-white">{r.trades}t · {r.win_rate_pct}%</span>
                      <span className={r.net_pnl_usd >= 0 ? "text-[#00C087]" : "text-[#F6465D]"}>
                        {r.net_pnl_usd >= 0 ? "+" : ""}${r.net_pnl_usd.toFixed(0)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Trades Ledger */}
          <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-medium text-white">
                Recent Simulated Trades (Latest {activeRun.trades_sample.length})
              </h2>
              <span className="font-mono text-[11px] text-[#A0A7B4]">
                Risk {activeRun.risk_per_trade_pct}%/trade · Min Odds {(activeRun.min_directional_prob * 100).toFixed(0)}% · Min Move ${activeRun.min_expected_move_usd}
              </span>
            </div>
            {activeRun.trades_sample.length === 0 ? (
              <div className="py-6 text-center text-xs text-[#A0A7B4]">
                Zero trades triggered under these thresholds in this window (100% NO_TRADE). Try lowering Min Move ($) or increasing the window.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="border-b border-white/10 text-[11px] uppercase text-[#A0A7B4]">
                    <tr>
                      <th className="py-2 pr-3">UTC Time</th>
                      <th className="py-2 pr-3">Dir</th>
                      <th className="py-2 pr-3">Entry</th>
                      <th className="py-2 pr-3">Exit</th>
                      <th className="py-2 pr-3">SL / TP</th>
                      <th className="py-2 pr-3">Lots</th>
                      <th className="py-2 pr-3">Reason</th>
                      <th className="py-2 pr-3 text-right">Net P&amp;L</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/5">
                    {activeRun.trades_sample.map((t, idx) => (
                      <tr key={`${t.timestamp}-${idx}`} className="hover:bg-white/[0.02]">
                        <td className="py-2 pr-3 text-[#A0A7B4]">{t.timestamp.replace("T", " ").slice(0, 16)}</td>
                        <td className="py-2 pr-3">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              t.direction === "BUY"
                                ? "bg-[#00C087]/15 text-[#00C087]"
                                : "bg-[#F6465D]/15 text-[#F6465D]"
                            }`}
                          >
                            {t.direction}
                          </span>
                        </td>
                        <td className="py-2 pr-3 text-white">${t.entry_price.toFixed(2)}</td>
                        <td className="py-2 pr-3 text-white">${t.exit_price.toFixed(2)}</td>
                        <td className="py-2 pr-3 text-[#A0A7B4]">
                          ${t.stop_loss.toFixed(1)} / ${t.take_profit.toFixed(1)}
                        </td>
                        <td className="py-2 pr-3 text-white">{t.lots.toFixed(2)}</td>
                        <td className="py-2 pr-3 text-[#A0A7B4]">{t.exit_reason}</td>
                        <td
                          className={`py-2 pr-3 text-right font-semibold ${
                            t.net_pnl_usd >= 0 ? "text-[#00C087]" : "text-[#F6465D]"
                          }`}
                        >
                          {t.net_pnl_usd >= 0 ? "+" : ""}${t.net_pnl_usd.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Saved History Strip */}
          {history.length > 1 && (
            <div className="rounded-xl border border-white/10 bg-[#1B2230] p-4">
              <div className="mb-2 text-sm font-medium text-white">Saved Backtest Runs</div>
              <div className="flex flex-wrap gap-2">
                {history.map((run) => (
                  <button
                    key={run.id}
                    type="button"
                    onClick={() => setActiveRun(run)}
                    className={`rounded-lg border px-3 py-1.5 text-left font-mono text-xs transition cursor-pointer ${
                      run.id === activeRun.id
                        ? "border-[#D4AF37] bg-[#D4AF37]/10 text-white"
                        : "border-white/10 bg-[#151A23] text-[#A0A7B4] hover:border-white/20"
                    }`}
                  >
                    {run.horizon} · {run.days}d · ≥${run.min_expected_move_usd} →{" "}
                    <span className={run.metrics.net_pnl_usd >= 0 ? "text-[#00C087]" : "text-[#F6465D]"}>
                      {run.metrics.net_pnl_usd >= 0 ? "+" : ""}${run.metrics.net_pnl_usd.toFixed(0)}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
