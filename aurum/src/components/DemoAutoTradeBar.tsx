import { useCallback, useEffect, useState } from "react";
import { ArrowUpRight, RefreshCw, ShieldCheck, XCircle } from "lucide-react";

interface ExecutionStatus {
  enabled: boolean;
  practice_only_locked: boolean;
  configured: boolean;
  oanda_env: string;
  risk_pct: number;
  max_daily_loss_pct: number;
  daily_loss_triggered: boolean;
  account: {
    accountId: string;
    currency: string;
    balance: number;
    nav: number;
    unrealizedPl: number;
    marginAvailable: number;
    openPosition: {
      side: "LONG" | "SHORT";
      units: number;
      averagePrice: number;
      unrealizedPl: number;
    } | null;
  } | null;
  recent_executions: Array<{
    id: string;
    direction: "BUY" | "SELL";
    units: number;
    entry_price: number;
    stop_loss: number;
    take_profit: number;
    status: string;
    reason: string;
    created_at: string;
  }>;
}

function currencySymbol(ccy?: string): string {
  if (ccy === "GBP") return "£";
  if (ccy === "EUR") return "€";
  return "$";
}

export function DemoAutoTradeBar({ gatewayBaseUrl = "" }: { gatewayBaseUrl?: string }) {
  const [status, setStatus] = useState<ExecutionStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const cleanBase = gatewayBaseUrl.replace(/\/+$/, "");

  const refresh = useCallback(async () => {
    try {
      const res = await fetch(`${cleanBase}/api/execution/status`);
      const body = await res.json();
      if (body?.ok && body.data) {
        setStatus(body.data as ExecutionStatus);
      }
    } catch {
      // ignore
    }
  }, [cleanBase]);

  useEffect(() => {
    void refresh();
    const id = setInterval(() => void refresh(), 15_000);
    return () => clearInterval(id);
  }, [refresh]);

  const toggleAutoTrade = async () => {
    if (!status) return;
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch(`${cleanBase}/api/execution/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !status.enabled }),
      });
      const body = await res.json();
      if (!res.ok || !body?.ok) {
        setNotice(body?.error?.message ?? "Could not update Auto-Trade state.");
      } else {
        setNotice(!status.enabled ? "Auto-Trade armed on OANDA Practice." : "Auto-Trade paused.");
      }
      await refresh();
    } finally {
      setBusy(false);
    }
  };

  const updateRisk = async (val: number) => {
    if (!Number.isFinite(val)) return;
    await fetch(`${cleanBase}/api/execution/config`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ risk_pct: val }),
    });
    await refresh();
  };

  const closePosition = async () => {
    setBusy(true);
    setNotice(null);
    try {
      const res = await fetch(`${cleanBase}/api/execution/close-position`, { method: "POST" });
      const body = await res.json();
      setNotice(body?.data?.message ?? body?.error?.message ?? "Position close requested.");
      await refresh();
    } finally {
      setBusy(false);
    }
  };

  const acc = status?.account;
  const sym = currencySymbol(acc?.currency);
  const pos = acc?.openPosition ?? null;
  const lastExec = status?.recent_executions?.[0] ?? null;

  return (
    <div className="space-y-3">
      {/* Pulsefolio-inspired 3-Card Top KPI Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Card 1: Account NAV */}
        <div className="rounded-2xl bg-[#111622] border border-white/[0.06] p-5 flex flex-col justify-between min-h-[124px]">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#8B95A5]">OANDA Practice NAV</span>
            <span className="inline-flex items-center gap-1 rounded-full bg-[#10B981]/10 px-2 py-0.5 text-[10px] font-medium text-[#10B981]">
              <ShieldCheck className="w-3 h-3" />
              DEMO
            </span>
          </div>
          <div className="mt-2">
            <div className="text-2xl font-bold tracking-tight text-white tabular-nums">
              {acc
                ? `${sym}${acc.nav.toLocaleString(undefined, { minimumFractionDigits: 2 })}`
                : "—"}
            </div>
            <div className="mt-1 flex items-center gap-2 text-xs font-mono">
              <span className="text-[#64748B]">
                Bal {acc ? `${sym}${acc.balance.toLocaleString(undefined, { minimumFractionDigits: 2 })}` : "—"}
              </span>
              {acc && (
                <span className={acc.unrealizedPl >= 0 ? "text-[#10B981]" : "text-[#F43F5E]"}>
                  {acc.unrealizedPl >= 0 ? "+" : ""}{sym}{acc.unrealizedPl.toFixed(2)} open
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Card 2: Open Position */}
        <div className="rounded-2xl bg-[#111622] border border-white/[0.06] p-5 flex flex-col justify-between min-h-[124px]">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#8B95A5]">Active XAU/USD Position</span>
            <span className="w-7 h-7 rounded-lg bg-[#10B981]/10 flex items-center justify-center text-[#10B981]">
              <ArrowUpRight className="w-4 h-4" />
            </span>
          </div>
          {pos ? (
            <div className="mt-2 flex items-end justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <span
                    className={`text-xl font-bold tabular-nums ${
                      pos.side === "LONG" ? "text-[#10B981]" : "text-[#F43F5E]"
                    }`}
                  >
                    {pos.side} {pos.units} oz
                  </span>
                </div>
                <div className="mt-1 text-xs font-mono text-[#8B95A5]">
                  Entry ${pos.averagePrice.toFixed(2)} ·{" "}
                  <span className={pos.unrealizedPl >= 0 ? "text-[#10B981]" : "text-[#F43F5E]"}>
                    {pos.unrealizedPl >= 0 ? "+" : ""}{sym}{pos.unrealizedPl.toFixed(2)}
                  </span>
                </div>
              </div>
              <button
                type="button"
                onClick={closePosition}
                disabled={busy}
                className="inline-flex items-center gap-1 rounded-xl bg-[#F43F5E]/15 px-3 py-1.5 text-xs font-medium text-[#F43F5E] hover:bg-[#F43F5E]/25 cursor-pointer transition"
              >
                <XCircle className="w-3.5 h-3.5" />
                Close
              </button>
            </div>
          ) : (
            <div className="mt-2">
              <div className="text-xl font-semibold text-white/90">Flat</div>
              <div className="mt-1 text-xs text-[#64748B]">
                Max 1 open position · 2h time-stop
              </div>
            </div>
          )}
        </div>

        {/* Card 3: Auto-Trade Execution Control (Pulsefolio pill toggle style) */}
        <div className="rounded-2xl bg-[#111622] border border-white/[0.06] p-5 flex flex-col justify-between min-h-[124px]">
          <div className="flex items-center justify-between">
            <span className="text-xs text-[#8B95A5]">Auto-Execution</span>
            <label className="inline-flex items-center gap-1.5 rounded-full bg-[#090D16] border border-white/[0.08] px-2.5 py-0.5 text-[11px] font-mono text-[#8B95A5]">
              <span>Risk</span>
              <select
                value={status?.risk_pct ?? 3}
                onChange={(e) => void updateRisk(Number(e.target.value))}
                className="bg-transparent text-white font-semibold focus:outline-none cursor-pointer"
              >
                <option value={1} className="bg-[#111622]">1%</option>
                <option value={2} className="bg-[#111622]">2%</option>
                <option value={3} className="bg-[#111622]">3%</option>
              </select>
            </label>
          </div>

          <div className="mt-2 flex items-center justify-between gap-3">
            <button
              type="button"
              onClick={toggleAutoTrade}
              disabled={busy || !status?.configured}
              className="inline-flex items-center gap-2.5 rounded-full bg-[#090D16] border border-white/[0.08] pl-3.5 pr-1.5 py-1.5 cursor-pointer disabled:opacity-50 transition hover:border-white/20"
            >
              <span className="flex items-center gap-1.5 text-xs font-medium text-white">
                <span
                  className={`w-2 h-2 rounded-full ${
                    status?.enabled ? "bg-[#10B981]" : "bg-[#64748B]"
                  }`}
                />
                {busy ? (
                  <RefreshCw className="w-3 h-3 animate-spin text-[#8B95A5]" />
                ) : status?.enabled ? (
                  "Auto-Trade ON"
                ) : (
                  "Auto-Trade OFF"
                )}
              </span>
              <span
                className={`w-9 h-5 rounded-full p-0.5 transition-colors flex items-center ${
                  status?.enabled ? "bg-[#10B981] justify-end" : "bg-white/15 justify-start"
                }`}
              >
                <span className="w-4 h-4 rounded-full bg-white shadow" />
              </span>
            </button>

            <span className="text-[11px] font-mono text-[#64748B] truncate max-w-[130px]">
              {lastExec ? `${lastExec.status}` : "53% Demo · MTF"}
            </span>
          </div>
        </div>
      </div>

      {notice && (
        <div className="rounded-xl bg-[#D4AF37]/10 border border-[#D4AF37]/25 px-4 py-2 text-xs text-[#D4AF37]">
          {notice}
        </div>
      )}
    </div>
  );
}
