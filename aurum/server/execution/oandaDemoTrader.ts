import type { Pool } from "pg";
import type { AppConfig, Logger } from "../config/index.ts";

const OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3";

export interface OandaAccountSummary {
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
}

export interface DemoExecutionRow {
  id: string;
  prediction_id: string;
  direction: "BUY" | "SELL";
  units: number;
  entry_price: number;
  stop_loss: number;
  take_profit: number;
  risk_pct: number;
  account_nav_before: number | null;
  oanda_order_id: string | null;
  oanda_trade_id: string | null;
  status: "FILLED" | "SKIPPED" | "REJECTED" | "ERROR";
  reason: string;
  created_at: string;
}

export interface LiveSignalPayload {
  id?: string;
  decision?: "BUY" | "SELL" | "NO_TRADE";
  reference_price?: number;
  trade_setup?: {
    direction: "BUY" | "SELL";
    entry_price: number;
    stop_loss: number;
    take_profit_1: number;
    structure_basis?: string;
  } | null;
}

export class OandaDemoTrader {
  private readonly cfg: AppConfig;
  private readonly pool: Pool | null;
  private readonly logger: Logger;

  private enabled = false;
  private riskPct = 3.0;
  private readonly maxDailyLossPct = 6.0;
  private dayKey: string | null = null;
  private dayStartNav: number | null = null;
  private dailyLossTriggered = false;
  private inFlight = false;

  constructor(cfg: AppConfig, pool: Pool | null, logger: Logger) {
    this.cfg = cfg;
    this.pool = pool;
    this.logger = logger;
    if (cfg.AUTO_TRADE_ON_BOOT && this.isPracticeConfigured()) {
      this.enabled = true;
      this.logger.info("OANDA Practice Auto-Trade ARMED automatically on boot (AUTO_TRADE_ON_BOOT=true)");
    }
  }

  public isPracticeConfigured(): boolean {
    return (
      this.cfg.OANDA_ENV === "practice" &&
      Boolean(this.cfg.OANDA_API_TOKEN?.trim()) &&
      Boolean(this.cfg.OANDA_ACCOUNT_ID?.trim())
    );
  }

  public setConfig(opts: { enabled?: boolean; risk_pct?: number }): {
    enabled: boolean;
    risk_pct: number;
    practice_only_locked: boolean;
  } {
    if (typeof opts.risk_pct === "number" && Number.isFinite(opts.risk_pct)) {
      this.riskPct = Math.max(0.25, Math.min(3.0, Math.round(opts.risk_pct * 100) / 100));
    }
    if (typeof opts.enabled === "boolean") {
      if (opts.enabled && !this.isPracticeConfigured()) {
        throw new Error(
          "Auto-Trade requires OANDA_ENV=practice with OANDA_API_TOKEN and OANDA_ACCOUNT_ID configured."
        );
      }
      this.enabled = opts.enabled;
      if (opts.enabled) {
        this.dailyLossTriggered = false;
      }
      this.logger.info("OANDA Practice Auto-Trade state updated", {
        enabled: this.enabled,
        risk_pct: this.riskPct,
      });
    }
    return {
      enabled: this.enabled,
      risk_pct: this.riskPct,
      practice_only_locked: true,
    };
  }

  private async oandaFetch(path: string, init: RequestInit = {}): Promise<any> {
    if (this.cfg.OANDA_ENV !== "practice") {
      throw new Error("SAFETY LOCK: Auto-execution is strictly restricted to OANDA practice accounts.");
    }
    const token = this.cfg.OANDA_API_TOKEN?.trim();
    const accountId = this.cfg.OANDA_ACCOUNT_ID?.trim();
    if (!token || !accountId) {
      throw new Error("OANDA_API_TOKEN or OANDA_ACCOUNT_ID is not configured.");
    }
    const url = `${OANDA_PRACTICE_BASE}/accounts/${encodeURIComponent(accountId)}${path}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 12_000);
    try {
      const res = await fetch(url, {
        ...init,
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
          Accept: "application/json",
          ...(init.headers ?? {}),
        },
        signal: controller.signal,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const msg = data?.errorMessage || data?.rejectReason || `OANDA HTTP ${res.status}`;
        throw new Error(String(msg));
      }
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  public async getAccountSnapshot(): Promise<OandaAccountSummary | null> {
    if (!this.isPracticeConfigured()) return null;
    try {
      const [sumRes, posRes] = await Promise.all([
        this.oandaFetch("/summary"),
        this.oandaFetch("/openPositions"),
      ]);
      const acc = sumRes?.account ?? {};
      const nav = Number(acc.NAV ?? acc.balance ?? 0);
      const balance = Number(acc.balance ?? 0);
      const unrealizedPl = Number(acc.unrealizedPL ?? 0);
      const marginAvailable = Number(acc.marginAvailable ?? 0);

      // Track UTC day-start NAV for daily drawdown circuit breaker
      const today = new Date().toISOString().slice(0, 10);
      if (this.dayKey !== today || this.dayStartNav === null) {
        this.dayKey = today;
        this.dayStartNav = nav > 0 ? nav : balance;
        this.dailyLossTriggered = false;
      }

      const positions: any[] = Array.isArray(posRes?.positions) ? posRes.positions : [];
      const xau = positions.find((p) => p?.instrument === "XAU_USD");
      let openPosition: OandaAccountSummary["openPosition"] = null;
      if (xau) {
        const longUnits = Number(xau.long?.units ?? 0);
        const shortUnits = Number(xau.short?.units ?? 0);
        if (longUnits > 0) {
          openPosition = {
            side: "LONG",
            units: longUnits,
            averagePrice: Number(xau.long?.averagePrice ?? 0),
            unrealizedPl: Number(xau.long?.unrealizedPL ?? 0),
          };
        } else if (shortUnits < 0) {
          openPosition = {
            side: "SHORT",
            units: Math.abs(shortUnits),
            averagePrice: Number(xau.short?.averagePrice ?? 0),
            unrealizedPl: Number(xau.short?.unrealizedPL ?? 0),
          };
        }
      }

      return {
        accountId: String(this.cfg.OANDA_ACCOUNT_ID),
        currency: String(acc.currency ?? "USD"),
        balance: Math.round(balance * 100) / 100,
        nav: Math.round(nav * 100) / 100,
        unrealizedPl: Math.round(unrealizedPl * 100) / 100,
        marginAvailable: Math.round(marginAvailable * 100) / 100,
        openPosition,
      };
    } catch (err) {
      this.logger.warn("Failed to fetch OANDA practice account summary", {
        error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
      });
      return null;
    }
  }

  public async listRecentExecutions(limit = 20): Promise<DemoExecutionRow[]> {
    if (!this.pool) return [];
    try {
      const { rows } = await this.pool.query(
        `SELECT id, prediction_id, direction, units, entry_price, stop_loss, take_profit,
                risk_pct, account_nav_before, oanda_order_id, oanda_trade_id, status, reason, created_at
         FROM demo_trade_executions
         ORDER BY created_at DESC
         LIMIT $1`,
        [Math.max(1, Math.min(limit, 50))]
      );
      return rows.map((r) => ({
        ...r,
        created_at: r.created_at instanceof Date ? r.created_at.toISOString() : String(r.created_at),
      }));
    } catch {
      return [];
    }
  }

  public async getStatus() {
    const [account, recent] = await Promise.all([
      this.getAccountSnapshot(),
      this.listRecentExecutions(15),
    ]);
    return {
      enabled: this.enabled,
      practice_only_locked: true,
      configured: this.isPracticeConfigured(),
      oanda_env: this.cfg.OANDA_ENV,
      risk_pct: this.riskPct,
      max_daily_loss_pct: this.maxDailyLossPct,
      daily_loss_triggered: this.dailyLossTriggered,
      account,
      recent_executions: recent,
    };
  }

  public async closeOpenGoldPosition(): Promise<{ closed: boolean; message: string }> {
    const snap = await this.getAccountSnapshot();
    if (!snap || !snap.openPosition) {
      return { closed: false, message: "No open XAU_USD demo position to close." };
    }
    const body =
      snap.openPosition.side === "LONG" ? { longUnits: "ALL" } : { shortUnits: "ALL" };
    await this.oandaFetch("/positions/XAU_USD/close", {
      method: "PUT",
      body: JSON.stringify(body),
    });
    this.logger.info("Closed open XAU_USD practice position", { side: snap.openPosition.side });
    return { closed: true, message: `Closed ${snap.openPosition.side} ${snap.openPosition.units} oz XAU_USD demo position.` };
  }

  private async recordExecution(entry: {
    prediction_id: string;
    direction: "BUY" | "SELL";
    units: number;
    entry_price: number;
    stop_loss: number;
    take_profit: number;
    account_nav_before: number | null;
    oanda_order_id?: string | null;
    oanda_trade_id?: string | null;
    status: "FILLED" | "SKIPPED" | "REJECTED" | "ERROR";
    reason: string;
    raw_response?: unknown;
  }): Promise<void> {
    if (!this.pool) return;
    try {
      await this.pool.query(
        `INSERT INTO demo_trade_executions (
           prediction_id, symbol, direction, units, entry_price, stop_loss, take_profit,
           risk_pct, account_nav_before, oanda_order_id, oanda_trade_id, status, reason, raw_response
         ) VALUES ($1, 'XAU/USD', $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
         ON CONFLICT (prediction_id) DO NOTHING`,
        [
          entry.prediction_id,
          entry.direction,
          entry.units,
          entry.entry_price,
          entry.stop_loss,
          entry.take_profit,
          this.riskPct,
          entry.account_nav_before,
          entry.oanda_order_id ?? null,
          entry.oanda_trade_id ?? null,
          entry.status,
          entry.reason,
          entry.raw_response ? JSON.stringify(entry.raw_response) : null,
        ]
      );
    } catch (err) {
      this.logger.warn("Failed to record demo_trade_executions row", {
        error: err instanceof Error ? err.message : "unknown",
      });
    }
  }

  public async executeSignal(pred: LiveSignalPayload): Promise<{
    executed: boolean;
    status: string;
    reason: string;
    order_id?: string;
  }> {
    if (!this.enabled) {
      return { executed: false, status: "DISABLED", reason: "Auto-Trade is currently OFF." };
    }
    if (!this.isPracticeConfigured()) {
      return { executed: false, status: "NOT_CONFIGURED", reason: "OANDA practice credentials not configured." };
    }
    if (!pred || (pred.decision !== "BUY" && pred.decision !== "SELL") || !pred.trade_setup) {
      return { executed: false, status: "NO_SIGNAL", reason: "Latest prediction is NO_TRADE." };
    }
    const predId = String(pred.id || `sig-${Date.now()}`);
    const setup = pred.trade_setup;

    // Idempotency check
    if (this.pool) {
      const existing = await this.pool.query(
        "SELECT status, reason FROM demo_trade_executions WHERE prediction_id = $1 LIMIT 1",
        [predId]
      );
      if (existing.rows.length > 0) {
        return {
          executed: false,
          status: "ALREADY_PROCESSED",
          reason: `Prediction ${predId.slice(0, 8)} already processed (${existing.rows[0].status}).`,
        };
      }
    }

    const snap = await this.getAccountSnapshot();
    if (!snap || snap.nav <= 0) {
      const reason = "Unable to read OANDA Practice account NAV.";
      await this.recordExecution({
        prediction_id: predId,
        direction: pred.decision,
        units: 0,
        entry_price: setup.entry_price,
        stop_loss: setup.stop_loss,
        take_profit: setup.take_profit_1,
        account_nav_before: null,
        status: "ERROR",
        reason,
      });
      return { executed: false, status: "ERROR", reason };
    }

    // Daily loss circuit breaker
    if (this.dayStartNav && this.dayStartNav > 0) {
      const ddPct = ((this.dayStartNav - snap.nav) / this.dayStartNav) * 100;
      if (ddPct >= this.maxDailyLossPct) {
        this.dailyLossTriggered = true;
        this.enabled = false;
        const reason = `Daily loss circuit breaker hit (-${ddPct.toFixed(2)}% >= ${this.maxDailyLossPct}%). Auto-Trade paused.`;
        await this.recordExecution({
          prediction_id: predId,
          direction: pred.decision,
          units: 0,
          entry_price: setup.entry_price,
          stop_loss: setup.stop_loss,
          take_profit: setup.take_profit_1,
          account_nav_before: snap.nav,
          status: "SKIPPED",
          reason,
        });
        return { executed: false, status: "SKIPPED", reason };
      }
    }

    // Max 1 open XAU_USD position at a time
    if (snap.openPosition) {
      const reason = `Skipped: existing ${snap.openPosition.side} ${snap.openPosition.units} oz XAU_USD position is already open.`;
      await this.recordExecution({
        prediction_id: predId,
        direction: pred.decision,
        units: 0,
        entry_price: setup.entry_price,
        stop_loss: setup.stop_loss,
        take_profit: setup.take_profit_1,
        account_nav_before: snap.nav,
        status: "SKIPPED",
        reason,
      });
      return { executed: false, status: "SKIPPED", reason };
    }

    // Size units (1 OANDA XAU_USD unit = 1 troy ounce) so SL risk <= riskPct% of live NAV
    const slDist = Math.max(Math.abs(setup.entry_price - setup.stop_loss), 1.0);
    const riskBudgetUsd = snap.nav * (this.riskPct / 100);
    const absUnits = Math.max(1, Math.floor(riskBudgetUsd / slDist));
    const signedUnits = pred.decision === "BUY" ? absUnits : -absUnits;

    const orderBody = {
      order: {
        type: "MARKET",
        instrument: "XAU_USD",
        units: String(signedUnits),
        timeInForce: "FOK",
        positionFill: "DEFAULT",
        stopLossOnFill: {
          price: setup.stop_loss.toFixed(2),
          timeInForce: "GTC",
        },
        takeProfitOnFill: {
          price: setup.take_profit_1.toFixed(2),
          timeInForce: "GTC",
        },
      },
    };

    try {
      const res = await this.oandaFetch("/orders", {
        method: "POST",
        body: JSON.stringify(orderBody),
      });
      const fill = res?.orderFillTransaction;
      const cancel = res?.orderCancelTransaction;
      if (fill) {
        const orderId = String(fill.id ?? "");
        const tradeId = String(fill.tradeOpened?.tradeID ?? "");
        const reason = `Filled ${pred.decision} ${absUnits} oz @ $${Number(fill.price ?? setup.entry_price).toFixed(2)} (SL $${setup.stop_loss.toFixed(2)} / TP $${setup.take_profit_1.toFixed(2)}).`;
        await this.recordExecution({
          prediction_id: predId,
          direction: pred.decision,
          units: signedUnits,
          entry_price: Number(fill.price ?? setup.entry_price),
          stop_loss: setup.stop_loss,
          take_profit: setup.take_profit_1,
          account_nav_before: snap.nav,
          oanda_order_id: orderId,
          oanda_trade_id: tradeId,
          status: "FILLED",
          reason,
          raw_response: res,
        });
        this.logger.info("OANDA Practice Demo trade filled", {
          direction: pred.decision,
          units: signedUnits,
          orderId,
          tradeId,
        });
        return { executed: true, status: "FILLED", reason, order_id: orderId };
      }
      const rejectReason = String(cancel?.reason ?? "Order was not filled by OANDA.");
      await this.recordExecution({
        prediction_id: predId,
        direction: pred.decision,
        units: signedUnits,
        entry_price: setup.entry_price,
        stop_loss: setup.stop_loss,
        take_profit: setup.take_profit_1,
        account_nav_before: snap.nav,
        status: "REJECTED",
        reason: rejectReason,
        raw_response: res,
      });
      return { executed: false, status: "REJECTED", reason: rejectReason };
    } catch (err) {
      const reason = err instanceof Error ? this.logger.redact(err.message) : "OANDA order failed";
      await this.recordExecution({
        prediction_id: predId,
        direction: pred.decision,
        units: signedUnits,
        entry_price: setup.entry_price,
        stop_loss: setup.stop_loss,
        take_profit: setup.take_profit_1,
        account_nav_before: snap.nav,
        status: "ERROR",
        reason,
      });
      return { executed: false, status: "ERROR", reason };
    }
  }

  public async checkAndExecuteLatest(): Promise<{
    executed: boolean;
    status: string;
    reason: string;
    order_id?: string;
  }> {
    if (!this.enabled) {
      return { executed: false, status: "DISABLED", reason: "Auto-Trade is OFF." };
    }
    if (this.inFlight) {
      return { executed: false, status: "BUSY", reason: "Execution check already running." };
    }
    const baseUrl = (this.cfg.ML_SERVICE_URL || "").trim().replace(/\/+$/, "");
    const token = (this.cfg.ML_SERVICE_TOKEN || "").trim();
    if (!baseUrl || !token) {
      return { executed: false, status: "UNAVAILABLE", reason: "ML_SERVICE_URL not configured." };
    }
    this.inFlight = true;
    try {
      const res = await fetch(`${baseUrl}/v1/predictions/run?horizon=both`, {
        method: "POST",
        headers: { "X-Service-Token": token, Accept: "application/json" },
      });
      const body = await res.json();
      const m15 = body?.data?.["15min"] as LiveSignalPayload | undefined;
      if (!m15) {
        return { executed: false, status: "NO_SIGNAL", reason: "No prediction returned by ML service." };
      }
      return await this.executeSignal(m15);
    } catch (err) {
      return {
        executed: false,
        status: "ERROR",
        reason: err instanceof Error ? this.logger.redact(err.message) : "Failed to poll ML prediction.",
      };
    } finally {
      this.inFlight = false;
    }
  }
}
