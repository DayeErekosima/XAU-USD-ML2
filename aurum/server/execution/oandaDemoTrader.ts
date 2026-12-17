import type { Pool } from "pg";
import type { AppConfig, Logger } from "../config/index.ts";
import type { ContextService } from "../context/index.ts";

const OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3";
export const MAX_HOLD_MINUTES_PARITY = 120; // Aligned with backtest.py max_hold_bars_15m = 8 (2 hours)

export interface PositionSizingInput {
  accountNav: number;
  accountCurrency: string;
  usdPerAccountCurrency: number | null;
  riskPct: number;
  slDistanceUsd: number;
  estimatedCostUsdPerOz: number;
}

export interface PositionSizingResult {
  ok: boolean;
  units: number;
  riskBudgetAccountCcy: number;
  riskBudgetUsd: number;
  estimatedLossAccountCcy: number;
  usdPerAccountCurrency: number;
  reason: string;
}

/**
 * Pure, deterministic, currency-aware position sizer for XAU_USD (1 OANDA unit = 1 troy oz).
 * Guarantees: estimatedLossAccountCcy <= accountNav * (riskPct / 100).
 */
export function calculatePracticePositionUnits(input: PositionSizingInput): PositionSizingResult {
  const ccy = (input.accountCurrency || "USD").toUpperCase().trim();
  const fx = ccy === "USD" ? 1.0 : input.usdPerAccountCurrency;
  const riskBudgetAccountCcy = input.accountNav * (input.riskPct / 100);

  if (!Number.isFinite(input.accountNav) || input.accountNav <= 0) {
    return {
      ok: false,
      units: 0,
      riskBudgetAccountCcy: 0,
      riskBudgetUsd: 0,
      estimatedLossAccountCcy: 0,
      usdPerAccountCurrency: fx ?? 0,
      reason: "Invalid account NAV.",
    };
  }
  if (fx === null || !Number.isFinite(fx) || fx <= 0) {
    return {
      ok: false,
      units: 0,
      riskBudgetAccountCcy: Math.round(riskBudgetAccountCcy * 100) / 100,
      riskBudgetUsd: 0,
      estimatedLossAccountCcy: 0,
      usdPerAccountCurrency: 0,
      reason: `Missing or invalid ${ccy}/USD FX conversion rate — refusing to oversize order.`,
    };
  }
  if (!Number.isFinite(input.slDistanceUsd) || input.slDistanceUsd <= 0) {
    return {
      ok: false,
      units: 0,
      riskBudgetAccountCcy: Math.round(riskBudgetAccountCcy * 100) / 100,
      riskBudgetUsd: 0,
      estimatedLossAccountCcy: 0,
      usdPerAccountCurrency: fx,
      reason: "Invalid stop-loss distance.",
    };
  }

  const costUsd = Math.max(0, Number.isFinite(input.estimatedCostUsdPerOz) ? input.estimatedCostUsdPerOz : 0);
  const riskPerOzUsd = input.slDistanceUsd + costUsd;
  const riskBudgetUsd = riskBudgetAccountCcy * fx;
  const units = Math.floor(riskBudgetUsd / riskPerOzUsd);

  if (units < 1) {
    return {
      ok: false,
      units: 0,
      riskBudgetAccountCcy: Math.round(riskBudgetAccountCcy * 100) / 100,
      riskBudgetUsd: Math.round(riskBudgetUsd * 100) / 100,
      estimatedLossAccountCcy: Math.round((riskPerOzUsd / fx) * 100) / 100,
      usdPerAccountCurrency: fx,
      reason: `Minimum 1 oz risk ($${riskPerOzUsd.toFixed(2)} = ${(riskPerOzUsd / fx).toFixed(2)} ${ccy}) exceeds ${input.riskPct}% budget (${riskBudgetAccountCcy.toFixed(2)} ${ccy}).`,
    };
  }

  const estLossUsd = units * riskPerOzUsd;
  const estLossAccountCcy = estLossUsd / fx;
  return {
    ok: true,
    units,
    riskBudgetAccountCcy: Math.round(riskBudgetAccountCcy * 100) / 100,
    riskBudgetUsd: Math.round(riskBudgetUsd * 100) / 100,
    estimatedLossAccountCcy: Math.round(estLossAccountCcy * 100) / 100,
    usdPerAccountCurrency: fx,
    reason: `Sized ${units} oz (${ccy}/USD=${fx.toFixed(4)}, est max loss ${estLossAccountCcy.toFixed(2)} ${ccy} <= ${riskBudgetAccountCcy.toFixed(2)} ${ccy}).`,
  };
}

export interface PartialTpBeEvaluation {
  shouldTrigger: boolean;
  closeUnits: number;
  newStopLossPrice: number | null;
  currentR: number;
  reason: string;
}

/**
 * Pure, deterministic 50% Partial Take-Profit @ +1.0R + Move SL to Breakeven evaluator.
 * Restart-safe: if currentStopLoss is already at or better than entryPrice (within $0.15),
 * it returns shouldTrigger = false so partial close is never executed twice.
 */
export function evaluatePartialTpAndBreakeven(input: {
  side: "LONG" | "SHORT";
  entryPrice: number;
  currentStopLoss: number;
  currentAbsUnits: number;
  liveBid: number;
  liveAsk: number;
  triggerR?: number;
}): PartialTpBeEvaluation {
  const triggerR = input.triggerR ?? 1.0;
  const { side, entryPrice, currentStopLoss, currentAbsUnits, liveBid, liveAsk } = input;
  if (!(entryPrice > 0 && currentStopLoss > 0 && currentAbsUnits >= 1 && liveBid > 0 && liveAsk > 0)) {
    return { shouldTrigger: false, closeUnits: 0, newStopLossPrice: null, currentR: 0, reason: "Invalid inputs." };
  }

  // Restart-safe guard: SL already moved to/past breakeven
  const alreadyAtBe =
    side === "LONG" ? currentStopLoss >= entryPrice - 0.15 : currentStopLoss <= entryPrice + 0.15;
  if (alreadyAtBe) {
    return {
      shouldTrigger: false,
      closeUnits: 0,
      newStopLossPrice: null,
      currentR: 0,
      reason: "SL is already at or beyond breakeven.",
    };
  }

  const slDist = Math.abs(entryPrice - currentStopLoss);
  if (slDist < 0.25) {
    return { shouldTrigger: false, closeUnits: 0, newStopLossPrice: null, currentR: 0, reason: "SL distance too small." };
  }

  const favorable = side === "LONG" ? liveBid - entryPrice : entryPrice - liveAsk;
  const currentR = favorable / slDist;
  if (currentR < triggerR) {
    return {
      shouldTrigger: false,
      closeUnits: 0,
      newStopLossPrice: null,
      currentR: Math.round(currentR * 100) / 100,
      reason: `Current move ${currentR.toFixed(2)}R < +${triggerR.toFixed(1)}R trigger.`,
    };
  }

  const closeUnits = Math.floor(currentAbsUnits / 2);
  return {
    shouldTrigger: true,
    closeUnits,
    newStopLossPrice: Math.round(entryPrice * 100) / 100,
    currentR: Math.round(currentR * 100) / 100,
    reason: `Reached +${currentR.toFixed(2)}R (>= +${triggerR.toFixed(1)}R): closing ${closeUnits} oz (50%) and moving SL to breakeven $${entryPrice.toFixed(2)}.`,
  };
}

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
    risk_multiplier?: number;
    mtf_tier?: string;
    structure_basis?: string;
  } | null;
}

export class OandaDemoTrader {
  private readonly cfg: AppConfig;
  private readonly pool: Pool | null;
  private readonly logger: Logger;
  private readonly contextService?: ContextService;

  private enabled = false;
  private riskPct = 3.0;
  private readonly maxDailyLossPct = 6.0;
  private readonly maxOpenTrades = 2;
  private readonly maxPositionUnits = 10;
  private readonly enablePartialTpBe = false; // Disabled per 180d/30d audit: full 1.8R-2.0R + 2h time-stop outperforms
  private readonly maxHoldMinutes = MAX_HOLD_MINUTES_PARITY;
  private dayKey: string | null = null;
  private dayStartNav: number | null = null;
  private dailyLossTriggered = false;
  private inFlight = false;
  private readonly partialBeTakenTradeIds = new Set<string>();
  private lastTradeManageMs = 0;
  private managingTrades = false;

  constructor(cfg: AppConfig, pool: Pool | null, logger: Logger, contextService?: ContextService) {
    this.cfg = cfg;
    this.pool = pool;
    this.logger = logger;
    this.contextService = contextService;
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

  /**
   * Step 1.2: Fetch live USD per 1 unit of account home currency from OANDA Practice pricing.
   * Example: GBP -> fetches GBP_USD (~1.27); CAD -> fetches USD_CAD (~1.40) and inverts (1/1.40).
   */
  public async getUsdPerAccountCurrency(currency: string): Promise<number | null> {
    const ccy = (currency || "USD").toUpperCase().trim();
    if (ccy === "USD") return 1.0;

    const directPairs = new Set(["GBP", "EUR", "AUD", "NZD"]);
    const instrument = directPairs.has(ccy) ? `${ccy}_USD` : `USD_${ccy}`;
    try {
      const data = await this.oandaFetch(`/pricing?instruments=${encodeURIComponent(instrument)}`);
      const price = Array.isArray(data?.prices) ? data.prices[0] : null;
      const bid = Number(price?.bids?.[0]?.price ?? 0);
      const ask = Number(price?.asks?.[0]?.price ?? 0);
      if (!(bid > 0 && ask > 0)) return null;
      const mid = (bid + ask) / 2;
      return directPairs.has(ccy) ? mid : 1.0 / mid;
    } catch (err) {
      this.logger.warn("Failed to fetch FX conversion rate from OANDA", {
        instrument,
        error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
      });
      return null;
    }
  }

  /**
   * Step 1.5: Restart-safe 2-hour time-stop parity with backtest.py (max_hold_bars_15m = 8).
   * Uses OANDA's broker-persisted `trade.openTime`, so service restarts never lose exit state.
   */
  public async enforceTimeStopIfExpired(now: Date = new Date()): Promise<{ closedCount: number; closedIds: string[] }> {
    if (!this.isPracticeConfigured()) return { closedCount: 0, closedIds: [] };
    try {
      const data = await this.oandaFetch("/openTrades");
      const trades: any[] = Array.isArray(data?.trades) ? data.trades : [];
      const closedIds: string[] = [];
      for (const tr of trades) {
        if (tr?.instrument !== "XAU_USD" || !tr?.id || !tr?.openTime) continue;
        const openedMs = Date.parse(String(tr.openTime));
        if (Number.isNaN(openedMs)) continue;
        const ageMin = (now.getTime() - openedMs) / 60_000;
        if (ageMin >= this.maxHoldMinutes) {
          await this.oandaFetch(`/trades/${encodeURIComponent(String(tr.id))}/close`, {
            method: "PUT",
            body: JSON.stringify({ units: "ALL" }),
          });
          closedIds.push(String(tr.id));
          this.logger.info("Closed expired XAU_USD practice trade (2h time-stop parity)", {
            tradeId: String(tr.id),
            ageMinutes: Math.round(ageMin),
          });
        }
      }
      return { closedCount: closedIds.length, closedIds };
    } catch (err) {
      this.logger.warn("Time-stop check failed", {
        error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
      });
      return { closedCount: 0, closedIds: [] };
    }
  }

  /**
   * Live 50% Partial Take-Profit @ +1.0R + Move SL to Breakeven on the remaining 50% runner.
   * Throttled to once every 15s and restart-safe (checks broker SL vs entry price).
   */
  public async manageOpenTradesPartialTpAndBreakeven(
    liveBid?: number | null,
    liveAsk?: number | null
  ): Promise<{ managedCount: number; managedIds: string[] }> {
    if (!this.enablePartialTpBe || !this.isPracticeConfigured()) return { managedCount: 0, managedIds: [] };
    if (!(typeof liveBid === "number" && liveBid > 0 && typeof liveAsk === "number" && liveAsk > 0)) {
      return { managedCount: 0, managedIds: [] };
    }
    const nowMs = Date.now();
    if (this.managingTrades || nowMs - this.lastTradeManageMs < 15_000) {
      return { managedCount: 0, managedIds: [] };
    }
    this.managingTrades = true;
    this.lastTradeManageMs = nowMs;
    try {
      const data = await this.oandaFetch("/openTrades");
      const trades: any[] = Array.isArray(data?.trades) ? data.trades : [];
      const managedIds: string[] = [];

      for (const tr of trades) {
        if (tr?.instrument !== "XAU_USD" || !tr?.id) continue;
        const tradeId = String(tr.id);
        if (this.partialBeTakenTradeIds.has(tradeId)) continue;

        const rawUnits = Number(tr.currentUnits ?? 0);
        const entryPrice = Number(tr.price ?? 0);
        const currentSl = Number(tr.stopLossOrder?.price ?? 0);
        if (!(Math.abs(rawUnits) >= 1 && entryPrice > 0 && currentSl > 0)) continue;

        const side: "LONG" | "SHORT" = rawUnits > 0 ? "LONG" : "SHORT";
        const evalRes = evaluatePartialTpAndBreakeven({
          side,
          entryPrice,
          currentStopLoss: currentSl,
          currentAbsUnits: Math.abs(rawUnits),
          liveBid,
          liveAsk,
          triggerR: 1.0,
        });
        if (!evalRes.shouldTrigger || evalRes.newStopLossPrice === null) continue;

        // 1) Close 50% of units to bank profit at +1.0R
        if (evalRes.closeUnits >= 1) {
          await this.oandaFetch(`/trades/${encodeURIComponent(tradeId)}/close`, {
            method: "PUT",
            body: JSON.stringify({ units: String(evalRes.closeUnits) }),
          });
        }

        // 2) Move Stop-Loss on remaining 50% runner to exact Breakeven (entry price)
        await this.oandaFetch(`/trades/${encodeURIComponent(tradeId)}/orders`, {
          method: "PUT",
          body: JSON.stringify({
            stopLoss: {
              price: evalRes.newStopLossPrice.toFixed(2),
              timeInForce: "GTC",
            },
          }),
        });

        this.partialBeTakenTradeIds.add(tradeId);
        managedIds.push(tradeId);
        this.logger.info("Executed 50% Partial TP @ +1.0R & moved SL to Breakeven", {
          tradeId,
          side,
          closedUnits: evalRes.closeUnits,
          remainingUnits: Math.abs(rawUnits) - evalRes.closeUnits,
          newStopLoss: evalRes.newStopLossPrice,
          currentR: evalRes.currentR,
        });
      }
      return { managedCount: managedIds.length, managedIds };
    } catch (err) {
      this.logger.warn("Partial TP / Breakeven check failed", {
        error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
      });
      return { managedCount: 0, managedIds: [] };
    } finally {
      this.managingTrades = false;
    }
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

    // Step 1.3: Immediate pre-order high-impact economic event lockout check
    if (this.contextService) {
      try {
        const evRisk = await this.contextService.getEventRisk(new Date());
        if (evRisk.in_risk_window) {
          const evTitle = evRisk.active_events?.[0]?.event ?? "High-impact USD release";
          const reason = `REJECTED_ECONOMIC_EVENT: High-impact event window active (${evTitle}).`;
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
      } catch (err) {
        this.logger.warn("Pre-order event risk check error", {
          error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
        });
      }
    }

    // Max 2 concurrent open XAU_USD trades for demo testing
    let openGoldTradeCount = snap.openPosition ? 1 : 0;
    try {
      const openTradesRes = await this.oandaFetch("/openTrades");
      const openTrades: any[] = Array.isArray(openTradesRes?.trades) ? openTradesRes.trades : [];
      openGoldTradeCount = openTrades.filter((t) => t?.instrument === "XAU_USD").length;
    } catch {
      // fallback to snap.openPosition count if /openTrades temporarily fails
    }
    if (openGoldTradeCount >= this.maxOpenTrades) {
      const reason = `Skipped: ${openGoldTradeCount} open XAU_USD trades already active (max ${this.maxOpenTrades}).`;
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

    // Step 1.2 + MTF tier scaling: 1.0x risk when ALIGNED (1H+4H+1D), 0.75x when MIXED
    const slDist = Math.abs(setup.entry_price - setup.stop_loss);
    const usdPerAccountCcy = await this.getUsdPerAccountCurrency(snap.currency);
    const estCostPerOzUsd = (this.cfg.ASSUMED_SPREAD_USD || 0.3) + 0.2;
    const riskMult =
      typeof setup.risk_multiplier === "number" && setup.risk_multiplier > 0 && setup.risk_multiplier <= 1.0
        ? setup.risk_multiplier
        : 1.0;
    const effectiveRiskPct = this.riskPct * riskMult;
    const sizing = calculatePracticePositionUnits({
      accountNav: snap.nav,
      accountCurrency: snap.currency,
      usdPerAccountCurrency: usdPerAccountCcy,
      riskPct: effectiveRiskPct,
      slDistanceUsd: slDist,
      estimatedCostUsdPerOz: estCostPerOzUsd,
    });
    if (!sizing.ok || sizing.units < 1) {
      await this.recordExecution({
        prediction_id: predId,
        direction: pred.decision,
        units: 0,
        entry_price: setup.entry_price,
        stop_loss: setup.stop_loss,
        take_profit: setup.take_profit_1,
        account_nav_before: snap.nav,
        status: "SKIPPED",
        reason: sizing.reason,
      });
      return { executed: false, status: "SKIPPED", reason: sizing.reason };
    }
    const scaledCap = Math.max(1, Math.round(this.maxPositionUnits * riskMult));
    const absUnits = Math.min(sizing.units, scaledCap);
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
      // Step 1.5: Always enforce 2-hour time-stop parity before evaluating a new entry
      await this.enforceTimeStopIfExpired();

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
