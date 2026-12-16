import { useCallback, useEffect, useState } from "react";
import { Bot, Power, RefreshCw, ShieldCheck, XCircle } from "lucide-react";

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
        setNotice(
          !status.enabled
            ? "OANDA Demo Auto-Trade ARMED — will auto-execute on every valid 1H Bias + 15m VWAP/FVG signal."
            : "OANDA Demo Auto-Trade paused."
        );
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
  const pos = acc?.openPosition ?? null;
  const lastExec = status?.recent_executions?.[0] ?? null;

  return (
    <div className="bg-[#151A23] border border-[#252E3F] rounded-lg px-4 py-3 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* Left: OANDA Practice Identity + Live NAV */}
        <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
          <span className="inline-flex items-center gap-1.5 rounded bg-[#D4AF37]/15 border border-[#D4AF37]/40 px-2 py-0.5 text-[11px] font-semibold text-[#D4AF37]">
            <ShieldCheck className="w-3.5 h-3.5" />
            OANDA DEMO (PRACTICE)
          </span>

          {acc ? (
            <>
              <span className="text-[#A0A7B4]">
                Balance:{" "}
                <strong className="text-white">
                  ${acc.balance.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                </strong>
              </span>
              <span className="text-[#252E3F]">|</span>
              <span className="text-[#A0A7B4]">
                NAV:{" "}
                <strong className="text-white">
                  ${acc.nav.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                </strong>
              </span>
              <span className="text-[#252E3F]">|</span>
              <span className="text-[#A0A7B4]">
                Open P&amp;L:{" "}
                <strong className={acc.unrealizedPl >= 0 ? "text-[#00C087]" : "text-[#F6465D]"}>
                  {acc.unrealizedPl >= 0 ? "+" : ""}${acc.unrealizedPl.toFixed(2)}
                </strong>
              </span>
            </>
          ) : (
            <span className="text-[#A0A7B4]">Connecting to OANDA Practice account...</span>
          )}
        </div>

        {/* Right: Open Position + Risk % + Auto-Trade Toggle */}
        <div className="flex flex-wrap items-center gap-2.5 text-xs font-mono">
          {pos ? (
            <div className="inline-flex items-center gap-2 rounded border border-white/10 bg-[#1B2230] px-2.5 py-1">
              <span className={pos.side === "LONG" ? "text-[#00C087] font-semibold" : "text-[#F6465D] font-semibold"}>
                {pos.side} {pos.units} oz
              </span>
              <span className="text-[#A0A7B4]">@ ${pos.averagePrice.toFixed(2)}</span>
              <span className={pos.unrealizedPl >= 0 ? "text-[#00C087]" : "text-[#F6465D]"}>
                ({pos.unrealizedPl >= 0 ? "+" : ""}${pos.unrealizedPl.toFixed(2)})
              </span>
              <button
                type="button"
                onClick={closePosition}
                disabled={busy}
                className="inline-flex items-center gap-1 rounded bg-[#F6465D]/15 px-1.5 py-0.5 text-[10px] text-[#F6465D] hover:bg-[#F6465D]/25 cursor-pointer"
              >
                <XCircle className="w-3 h-3" />
                Close
              </button>
            </div>
          ) : (
            <span className="text-[11px] text-[#A0A7B4]">No Open XAU/USD Trade</span>
          )}

          <label className="inline-flex items-center gap-1.5 rounded border border-white/10 bg-[#0B0E14] px-2 py-1 text-[11px] text-[#A0A7B4]">
            <span>Risk</span>
            <select
              value={status?.risk_pct ?? 3}
              onChange={(e) => void updateRisk(Number(e.target.value))}
              className="bg-transparent text-white font-semibold focus:outline-none cursor-pointer"
            >
              <option value={1} className="bg-[#151A23]">1.0%</option>
              <option value={2} className="bg-[#151A23]">2.0%</option>
              <option value={3} className="bg-[#151A23]">3.0%</option>
            </select>
          </label>

          <button
            type="button"
            onClick={toggleAutoTrade}
            disabled={busy || !status?.configured}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition cursor-pointer disabled:opacity-50 ${
              status?.enabled
                ? "bg-[#00C087] text-[#0B0E14] hover:bg-[#00d494]"
                : "bg-[#1B2230] border border-white/15 text-[#A0A7B4] hover:text-white hover:border-[#D4AF37]/50"
            }`}
          >
            {busy ? (
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            ) : status?.enabled ? (
              <Bot className="w-3.5 h-3.5" />
            ) : (
              <Power className="w-3.5 h-3.5" />
            )}
            <span>{status?.enabled ? "Auto-Trade: ON" : "Auto-Trade: OFF"}</span>
          </button>
        </div>
      </div>

      {(notice || lastExec) && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/5 pt-1.5 text-[11px] font-mono text-[#A0A7B4]">
          <span className="text-[#D4AF37]">{notice ?? ""}</span>
          {lastExec && (
            <span>
              Last order: <strong className="text-white">{lastExec.status}</strong> — {lastExec.reason}
            </span>
          )}
        </div>
      )}
    </div>
  );
}
