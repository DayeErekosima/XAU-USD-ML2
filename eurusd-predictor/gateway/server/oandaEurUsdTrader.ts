import fs from "node:fs";
import path from "node:path";

const OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3";
export const MAX_HOLD_MINUTES_PARITY = 120;

export interface EurUsdExecutionRecord {
  timestamp: string;
  prediction_id: string;
  direction: "BUY" | "SELL";
  units: number;
  entry_price: number;
  stop_loss: number;
  take_profit: number;
  status: "FILLED" | "SKIPPED" | "REJECTED" | "ERROR";
  reason: string;
  order_id?: string;
}

export class OandaEurUsdDemoTrader {
  private readonly token: string;
  private readonly accountId: string;
  private enabled = false;
  private riskPct = 1.0;
  private readonly maxOpenTrades = 2;
  private readonly maxUnits = 10_000; // 0.10 mini-lot max for demo safety
  private readonly maxDailyLossPct = 6.0;
  private dayKey: string | null = null;
  private dayStartNav: number | null = null;
  private readonly processedIds = new Set<string>();
  private readonly recent: EurUsdExecutionRecord[] = [];

  constructor(token: string, accountId: string) {
    this.token = token;
    this.accountId = accountId;
  }

  public isConfigured(): boolean {
    return Boolean(this.token && this.accountId);
  }

  public setConfig(opts: { enabled?: boolean; risk_pct?: number }) {
    if (typeof opts.enabled === "boolean") this.enabled = opts.enabled;
    if (typeof opts.risk_pct === "number" && opts.risk_pct >= 0.25 && opts.risk_pct <= 3.0) {
      this.riskPct = Math.round(opts.risk_pct * 100) / 100;
    }
    return { enabled: this.enabled, risk_pct: this.riskPct, practice_only_locked: true };
  }

  private async oandaFetch(endpoint: string, init: RequestInit = {}): Promise<any> {
    const res = await fetch(`${OANDA_PRACTICE_BASE}/accounts/${encodeURIComponent(this.accountId)}${endpoint}`, {
      ...init,
      headers: {
        Authorization: `Bearer ${this.token}`,
        "Content-Type": "application/json",
        ...(init.headers ?? {}),
      },
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(String(data?.errorMessage || data?.rejectReason || `OANDA HTTP ${res.status}`));
    return data;
  }

  public async getAccountSnapshot() {
    if (!this.isConfigured()) return null;
    try {
      const [sumRes, trRes] = await Promise.all([
        this.oandaFetch("/summary"),
        this.oandaFetch("/openTrades"),
      ]);
      const acc = sumRes?.account ?? {};
      const nav = Number(acc.NAV ?? acc.balance ?? 0);
      const today = new Date().toISOString().slice(0, 10);
      if (this.dayKey !== today || this.dayStartNav === null) {
        this.dayKey = today;
        this.dayStartNav = nav;
      }
      const eurTrades = (Array.isArray(trRes?.trades) ? trRes.trades : []).filter(
        (t: any) => t?.instrument === "EUR_USD"
      );
      return {
        accountId: this.accountId,
        currency: String(acc.currency ?? "USD"),
        balance: Math.round(Number(acc.balance ?? 0) * 100) / 100,
        nav: Math.round(nav * 100) / 100,
        unrealizedPl: Math.round(Number(acc.unrealizedPL ?? 0) * 100) / 100,
        openTrades: eurTrades.map((t: any) => ({
          id: String(t.id),
          side: Number(t.currentUnits) > 0 ? "LONG" : "SHORT",
          units: Math.abs(Number(t.currentUnits)),
          price: Number(t.price),
          unrealizedPl: Number(t.unrealizedPL ?? 0),
        })),
      };
    } catch {
      return null;
    }
  }

  public async getStatus() {
    return {
      enabled: this.enabled,
      practice_only_locked: true,
      configured: this.isConfigured(),
      symbol: "EUR/USD",
      risk_pct: this.riskPct,
      max_units: this.maxUnits,
      max_open_trades: this.maxOpenTrades,
      account: await this.getAccountSnapshot(),
      recent_executions: this.recent.slice(0, 15),
    };
  }

  public async enforceTimeStopIfExpired(): Promise<number> {
    if (!this.isConfigured()) return 0;
    try {
      const data = await this.oandaFetch("/openTrades");
      const trades: any[] = Array.isArray(data?.trades) ? data.trades : [];
      let closed = 0;
      const nowMs = Date.now();
      for (const t of trades) {
        if (t?.instrument !== "EUR_USD" || !t?.openTime) continue;
        const ageMin = (nowMs - Date.parse(String(t.openTime))) / 60_000;
        if (ageMin >= MAX_HOLD_MINUTES_PARITY) {
          await this.oandaFetch(`/trades/${encodeURIComponent(String(t.id))}/close`, {
            method: "PUT",
            body: JSON.stringify({ units: "ALL" }),
          });
          closed++;
        }
      }
      return closed;
    } catch {
      return 0;
    }
  }

  public async executeSignal(pred: any): Promise<EurUsdExecutionRecord> {
    const now = new Date().toISOString();
    const setup = pred?.trade_setup;
    const predId = String(pred?.id || `eur-${Date.now()}`);
    const baseRec = {
      timestamp: now,
      prediction_id: predId,
      direction: (pred?.decision === "BUY" ? "BUY" : "SELL") as "BUY" | "SELL",
      units: 0,
      entry_price: Number(setup?.entry_price ?? 0),
      stop_loss: Number(setup?.stop_loss ?? 0),
      take_profit: Number(setup?.take_profit_1 ?? 0),
    };

    if (!this.enabled) return { ...baseRec, status: "SKIPPED", reason: "Auto-Trade is OFF." };
    if (!this.isConfigured()) return { ...baseRec, status: "SKIPPED", reason: "OANDA practice credentials missing." };
    if (!setup || (pred?.decision !== "BUY" && pred?.decision !== "SELL")) {
      return { ...baseRec, status: "SKIPPED", reason: "No trade signal." };
    }
    if (this.processedIds.has(predId)) {
      return { ...baseRec, status: "SKIPPED", reason: "Already processed." };
    }

    await this.enforceTimeStopIfExpired();
    const snap = await this.getAccountSnapshot();
    if (!snap || snap.nav <= 0) return { ...baseRec, status: "ERROR", reason: "Could not read OANDA NAV." };

    if (this.dayStartNav && ((this.dayStartNav - snap.nav) / this.dayStartNav) * 100 >= this.maxDailyLossPct) {
      this.enabled = false;
      return { ...baseRec, status: "SKIPPED", reason: "6% daily drawdown circuit breaker triggered." };
    }
    if (snap.openTrades.length >= this.maxOpenTrades) {
      return { ...baseRec, status: "SKIPPED", reason: `Max ${this.maxOpenTrades} open EUR_USD trades reached.` };
    }

    const mult = typeof setup.risk_multiplier === "number" ? Math.min(Math.max(setup.risk_multiplier, 0.25), 1.0) : 1.0;
    const absUnits = Math.max(1000, Math.round((this.maxUnits * mult) / 1000) * 1000);
    const signedUnits = pred.decision === "BUY" ? absUnits : -absUnits;

    try {
      const res = await this.oandaFetch("/orders", {
        method: "POST",
        body: JSON.stringify({
          order: {
            type: "MARKET",
            instrument: "EUR_USD",
            units: String(signedUnits),
            timeInForce: "FOK",
            positionFill: "DEFAULT",
            stopLossOnFill: { price: Number(setup.stop_loss).toFixed(5), timeInForce: "GTC" },
            takeProfitOnFill: { price: Number(setup.take_profit_1).toFixed(5), timeInForce: "GTC" },
          },
        }),
      });
      this.processedIds.add(predId);
      const fill = res?.orderFillTransaction;
      const rec: EurUsdExecutionRecord = fill
        ? {
            ...baseRec,
            units: signedUnits,
            entry_price: Number(fill.price ?? setup.entry_price),
            status: "FILLED",
            order_id: String(fill.id ?? ""),
            reason: `Filled ${pred.decision} ${absUnits} units EUR_USD @ ${Number(fill.price ?? setup.entry_price).toFixed(5)}`,
          }
        : {
            ...baseRec,
            status: "REJECTED",
            reason: String(res?.orderCancelTransaction?.reason ?? "Order rejected"),
          };
      this.recent.unshift(rec);
      return rec;
    } catch (err) {
      const rec: EurUsdExecutionRecord = {
        ...baseRec,
        status: "ERROR",
        reason: err instanceof Error ? err.message : "Order failed",
      };
      this.recent.unshift(rec);
      return rec;
    }
  }
}

export function loadOandaEnv(projectRoot: string): { token: string; accountId: string } {
  let token = process.env.OANDA_API_TOKEN || "";
  let accountId = process.env.OANDA_ACCOUNT_ID || "";
  if (token && accountId) return { token, accountId };
  for (const p of [path.join(projectRoot, ".env"), path.join(projectRoot, "..", "aurum", ".env")]) {
    if (!fs.existsSync(p)) continue;
    for (const raw of fs.readFileSync(p, "utf-8").split(/\r?\n/)) {
      const line = raw.trim();
      if (!line || line.startsWith("#") || !line.includes("=")) continue;
      const idx = line.indexOf("=");
      const k = line.slice(0, idx).trim();
      const v = line.slice(idx + 1).trim().replace(/^["']|["']$/g, "");
      if (k === "OANDA_API_TOKEN" && !token) token = v;
      if (k === "OANDA_ACCOUNT_ID" && !accountId) accountId = v;
    }
  }
  return { token, accountId };
}
