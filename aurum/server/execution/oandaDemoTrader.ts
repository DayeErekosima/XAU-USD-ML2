import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import type { Pool } from "pg";
import type { AppConfig, Logger } from "../config/index.ts";
import type { ContextService } from "../context/index.ts";
import { deliverPhoneNotification, loadAlertsConfig } from "../api/reviewRouter.ts";

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKSPACE_ROOT = path.resolve(__dirname, "..", "..", "..");
const NEXT_CANDLE_DIR = path.resolve(WORKSPACE_ROOT, "NEXT_CANDLE_AI");
const PYTHON_BIN = path.resolve(WORKSPACE_ROOT, "ml-service", ".venv", "bin", "python");
const EVALUATOR_SCRIPT = path.resolve(NEXT_CANDLE_DIR, "src", "zones", "live_6system_evaluator.py");
const GOLD_ML_OUTLOOK_SCRIPT = path.resolve(NEXT_CANDLE_DIR, "src", "gold_ml_v2", "live_gold_ml_outlook.py");
const TRADE_META_PATH = path.resolve(__dirname, "..", "config", "rule_trade_meta.json");
const EXECUTIONS_LOG_PATH = path.resolve(__dirname, "..", "config", "demo_executions.json");

interface LocalExecRecord {
  id: string;
  prediction_id: string;
  symbol: string;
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

function loadLocalExecutions(): LocalExecRecord[] {
  try {
    if (!fs.existsSync(EXECUTIONS_LOG_PATH)) return [];
    const parsed = JSON.parse(fs.readFileSync(EXECUTIONS_LOG_PATH, "utf-8"));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveLocalExecutions(rows: LocalExecRecord[]): void {
  if (process.env.VITEST || process.env.NODE_ENV === "test") return;
  try {
    fs.mkdirSync(path.dirname(EXECUTIONS_LOG_PATH), { recursive: true });
    fs.writeFileSync(EXECUTIONS_LOG_PATH, JSON.stringify(rows.slice(0, 200), null, 2), "utf-8");
  } catch {
    // Non-fatal
  }
}

const OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com/v3";
export const MAX_HOLD_MINUTES_PARITY = 72 * 60; // Default 72h cap; overridden per trade (24h/48h/72h)

type RuleInstrument = "XAU_USD" | "EUR_USD" | "GBP_JPY" | "USD_JPY" | "NAS100_USD";
const RULE_INSTRUMENTS = new Set<string>(["XAU_USD", "EUR_USD", "GBP_JPY", "USD_JPY", "NAS100_USD"]);

function instrumentDecimals(inst: RuleInstrument): number {
  if (inst === "EUR_USD") return 5;
  if (inst === "GBP_JPY" || inst === "USD_JPY") return 3;
  if (inst === "NAS100_USD") return 1;
  return 2;
}

function normalizeRuleInstrument(raw: unknown): RuleInstrument {
  const s = String(raw ?? "");
  if (s === "EUR_USD" || s === "GBP_JPY" || s === "USD_JPY" || s === "NAS100_USD") return s;
  return "XAU_USD";
}

function displaySymbol(inst: RuleInstrument): "XAU/USD" | "EUR/USD" | "GBP/JPY" | "USD/JPY" | "NAS100" {
  if (inst === "EUR_USD") return "EUR/USD";
  if (inst === "GBP_JPY") return "GBP/JPY";
  if (inst === "USD_JPY") return "USD/JPY";
  if (inst === "NAS100_USD") return "NAS100";
  return "XAU/USD";
}

interface RuleTradeMeta {
  system: string;
  instrument: RuleInstrument;
  partialTpR: number;
  maxHoldMinutes: number;
  openedAt: string;
}

function loadTradeMeta(): Record<string, RuleTradeMeta> {
  try {
    if (!fs.existsSync(TRADE_META_PATH)) return {};
    return JSON.parse(fs.readFileSync(TRADE_META_PATH, "utf-8"));
  } catch {
    return {};
  }
}

function saveTradeMeta(meta: Record<string, RuleTradeMeta>): void {
  if (process.env.VITEST || process.env.NODE_ENV === "test") return;
  try {
    fs.mkdirSync(path.dirname(TRADE_META_PATH), { recursive: true });
    fs.writeFileSync(TRADE_META_PATH, JSON.stringify(meta, null, 2), "utf-8");
  } catch {
    // Non-fatal
  }
}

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
  instrument?: RuleInstrument;
}): PartialTpBeEvaluation {
  const triggerR = input.triggerR ?? 0.70;
  const inst: RuleInstrument = input.instrument ?? "XAU_USD";
  const decimals = instrumentDecimals(inst);
  const beEps =
    inst === "EUR_USD"
      ? 0.00015
      : inst === "GBP_JPY" || inst === "USD_JPY"
      ? 0.015
      : inst === "NAS100_USD"
      ? 0.50
      : 0.15;
  const minSlDist =
    inst === "EUR_USD"
      ? 0.00015
      : inst === "GBP_JPY" || inst === "USD_JPY"
      ? 0.015
      : inst === "NAS100_USD"
      ? 1.0
      : 0.25;
  const mult = Math.pow(10, decimals);

  const { side, entryPrice, currentStopLoss, currentAbsUnits, liveBid, liveAsk } = input;
  if (!(entryPrice > 0 && currentStopLoss > 0 && currentAbsUnits >= 1 && liveBid > 0 && liveAsk > 0)) {
    return { shouldTrigger: false, closeUnits: 0, newStopLossPrice: null, currentR: 0, reason: "Invalid inputs." };
  }

  // Restart-safe guard: SL already moved to/past breakeven
  const alreadyAtBe =
    side === "LONG" ? currentStopLoss >= entryPrice - beEps : currentStopLoss <= entryPrice + beEps;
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
  if (slDist < minSlDist) {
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
      reason: `Current move ${currentR.toFixed(2)}R < +${triggerR.toFixed(2)}R trigger.`,
    };
  }

  const closeUnits = Math.floor(currentAbsUnits / 2);
  const bePrice = Math.round(entryPrice * mult) / mult;
  return {
    shouldTrigger: true,
    closeUnits,
    newStopLossPrice: bePrice,
    currentR: Math.round(currentR * 100) / 100,
    reason: `Reached +${currentR.toFixed(2)}R (>= +${triggerR.toFixed(2)}R): closing ${closeUnits} units (50%) and moving SL to breakeven ${bePrice.toFixed(decimals)}.`,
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
  system?: string;
  instrument?: RuleInstrument;
  decision?: "BUY" | "SELL" | "NO_TRADE";
  order_type?: "MARKET" | "LIMIT";
  limit_price?: number | null;
  gtd_hours?: number | null;
  partial_tp_r?: number;
  max_hold_hours?: number;
  reason?: string;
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
  private riskPct = 5.0; // Demo set to 5% risk/trade (adjustable 0.25% - 5%)
  private configVersion = 1;
  private readonly maxDailyLossPct = 15.0;
  private readonly maxOpenTrades = 1; // Audited Max 1 open trade PER PAIR across all 5 markets
  private readonly maxPositionUnitsGold = 500;
  private readonly maxPositionUnitsEur = 2_000_000;
  private readonly maxPositionUnitsNas = 250;
  private readonly enablePartialTpBe = true; // Active 50% Partial TP + Breakeven across all 15 rule systems
  private readonly maxHoldMinutes = MAX_HOLD_MINUTES_PARITY;
  private dayKey: string | null = null;
  private dayStartNav: number | null = null;
  private dailyLossTriggered = false;
  private inFlight = false;
  private readonly partialBeTakenTradeIds = new Set<string>();
  private lastTradeManageMs = 0;
  private managingTrades = false;
  private mlOutlookCache: { ts: number; data: any } | null = null;
  private livePricesCache: {
    ts: number;
    prices: {
      XAU_USD: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null;
      EUR_USD: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      GBP_JPY: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      USD_JPY: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      NAS100_USD: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null;
    };
  } | null = null;
  private livePricesInFlight: Promise<boolean> | null = null;

  constructor(cfg: AppConfig, pool: Pool | null, logger: Logger, contextService?: ContextService) {
    this.cfg = cfg;
    this.pool = pool;
    this.logger = logger;
    this.contextService = contextService;
    if (this.isPracticeConfigured()) {
      this.enabled = true;
      this.logger.info(
        "15-System Rule Engine OANDA Practice Auto-Trade ARMED automatically on boot (5% risk, Max 1/pair: XAU_USD, EUR_USD, GBP_JPY, USD_JPY, NAS100_USD)"
      );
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
    config_version: number;
    practice_only_locked: boolean;
  } {
    if (typeof opts.risk_pct === "number" && Number.isFinite(opts.risk_pct)) {
      this.riskPct = Math.max(0.25, Math.min(5.0, Math.round(opts.risk_pct * 100) / 100));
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
    }
    this.configVersion += 1;
    this.logger.info("OANDA Practice Auto-Trade state updated", {
      enabled: this.enabled,
      risk_pct: this.riskPct,
      config_version: this.configVersion,
    });
    return {
      enabled: this.enabled,
      risk_pct: this.riskPct,
      config_version: this.configVersion,
      practice_only_locked: true,
    };
  }

  public async armAutoTrade(expectedVersion?: number): Promise<{
    ok: boolean;
    status: number;
    error?: string;
    enabled: boolean;
    risk_pct: number;
    config_version: number;
  }> {
    if (!this.isPracticeConfigured()) {
      return {
        ok: false,
        status: 503,
        error: "Broker practice credentials are not configured.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
    if (typeof expectedVersion === "number" && expectedVersion !== this.configVersion) {
      return {
        ok: false,
        status: 409,
        error: "Settings changed in another tab. Refresh and try again.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
    const versionAtStart = this.configVersion;
    try {
      await this.oandaFetch("/pricing?instruments=XAU_USD");
    } catch {
      return {
        ok: false,
        status: 503,
        error: "Cannot turn on auto-trade while broker pricing is unreachable.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
    // Re-check version AFTER await so a Pause or risk change during the fetch is NEVER overridden
    if (this.configVersion !== versionAtStart) {
      return {
        ok: false,
        status: 409,
        error: "Auto-trade state changed while verifying broker pricing. Refresh and try again.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
    this.enabled = true;
    this.dailyLossTriggered = false;
    this.configVersion += 1;
    return {
      ok: true,
      status: 200,
      enabled: this.enabled,
      risk_pct: this.riskPct,
      config_version: this.configVersion,
    };
  }

  public pauseAutoTrade(): {
    ok: true;
    enabled: false;
    risk_pct: number;
    config_version: number;
  } {
    this.enabled = false;
    this.configVersion += 1;
    return {
      ok: true,
      enabled: false,
      risk_pct: this.riskPct,
      config_version: this.configVersion,
    };
  }

  public setRiskPctOnly(riskPct: number, expectedVersion?: number): {
    ok: boolean;
    status: number;
    error?: string;
    enabled: boolean;
    risk_pct: number;
    config_version: number;
  } {
    if (typeof expectedVersion === "number" && expectedVersion !== this.configVersion) {
      return {
        ok: false,
        status: 409,
        error: "Settings changed in another tab. Refresh and try again.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
    if (!Number.isFinite(riskPct) || riskPct < 0.25 || riskPct > 5.0) {
      return {
        ok: false,
        status: 400,
        error: "Risk per trade must be between 0.25% and 5%.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
    this.riskPct = Math.round(riskPct * 100) / 100;
    this.configVersion += 1;
    return {
      ok: true,
      status: 200,
      enabled: this.enabled,
      risk_pct: this.riskPct,
      config_version: this.configVersion,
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
      const metaMap = loadTradeMeta();
      const closedIds: string[] = [];
      for (const tr of trades) {
        const inst = String(tr?.instrument ?? "");
        if (!RULE_INSTRUMENTS.has(inst) || !tr?.id || !tr?.openTime) continue;
        const openedMs = Date.parse(String(tr.openTime));
        if (Number.isNaN(openedMs)) continue;
        const tradeId = String(tr.id);
        const maxMin = metaMap[tradeId]?.maxHoldMinutes ?? this.maxHoldMinutes;
        const ageMin = (now.getTime() - openedMs) / 60_000;
        if (ageMin >= maxMin) {
          await this.oandaFetch(`/trades/${encodeURIComponent(tradeId)}/close`, {
            method: "PUT",
            body: JSON.stringify({ units: "ALL" }),
          });
          closedIds.push(tradeId);
          this.logger.info("Closed expired demo trade (time-stop reached)", {
            instrument: inst,
            tradeId,
            ageMinutes: Math.round(ageMin),
            maxHoldMinutes: maxMin,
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
   * Live 50% Partial Take-Profit + Move SL to Breakeven across both XAU_USD and EUR_USD.
   * Throttled to once every 15s and restart-safe (checks broker SL vs entry price).
   */
  public async manageOpenTradesPartialTpAndBreakeven(
    liveBid?: number | null,
    liveAsk?: number | null
  ): Promise<{ managedCount: number; managedIds: string[] }> {
    if (!this.enablePartialTpBe || !this.isPracticeConfigured()) return { managedCount: 0, managedIds: [] };
    const nowMs = Date.now();
    if (this.managingTrades || nowMs - this.lastTradeManageMs < 15_000) {
      return { managedCount: 0, managedIds: [] };
    }
    this.managingTrades = true;
    this.lastTradeManageMs = nowMs;
    try {
      const data = await this.oandaFetch("/openTrades");
      const trades: any[] = Array.isArray(data?.trades) ? data.trades : [];
      const activeRuleTrades = trades.filter(
        (tr) => RULE_INSTRUMENTS.has(String(tr?.instrument ?? "")) && tr?.id
      );
      if (activeRuleTrades.length === 0) return { managedCount: 0, managedIds: [] };

      const metaMap = loadTradeMeta();
      const managedIds: string[] = [];

      const liveQuotes: Record<string, { bid: number; ask: number }> = {};
      if (typeof liveBid === "number" && liveBid > 0 && typeof liveAsk === "number" && liveAsk > 0) {
        liveQuotes["XAU_USD"] = { bid: liveBid, ask: liveAsk };
      }
      const needFx = activeRuleTrades
        .map((t) => String(t.instrument))
        .filter((inst) => inst !== "XAU_USD");
      if (needFx.length > 0) {
        try {
          const uniq = Array.from(new Set(needFx)).join(",");
          const pData = await this.oandaFetch(`/pricing?instruments=${encodeURIComponent(uniq)}`);
          for (const p of Array.isArray(pData?.prices) ? pData.prices : []) {
            const b = Number(p?.bids?.[0]?.price ?? 0);
            const a = Number(p?.asks?.[0]?.price ?? 0);
            if (b > 0 && a > 0 && p?.instrument) {
              liveQuotes[String(p.instrument)] = { bid: b, ask: a };
            }
          }
        } catch {
          // Non-fatal
        }
      }

      for (const tr of activeRuleTrades) {
        const inst = tr.instrument as RuleInstrument;
        const tradeId = String(tr.id);
        if (this.partialBeTakenTradeIds.has(tradeId)) continue;

        const q = liveQuotes[inst];
        if (!q || !(q.bid > 0 && q.ask > 0)) continue;

        const rawUnits = Number(tr.currentUnits ?? 0);
        const entryPrice = Number(tr.price ?? 0);
        const currentSl = Number(tr.stopLossOrder?.price ?? 0);
        if (!(Math.abs(rawUnits) >= 1 && entryPrice > 0 && currentSl > 0)) continue;

        const side: "LONG" | "SHORT" = rawUnits > 0 ? "LONG" : "SHORT";
        const triggerR = metaMap[tradeId]?.partialTpR ?? (inst === "EUR_USD" ? 1.0 : 0.70);
        const decimals = instrumentDecimals(inst);

        const evalRes = evaluatePartialTpAndBreakeven({
          side,
          entryPrice,
          currentStopLoss: currentSl,
          currentAbsUnits: Math.abs(rawUnits),
          liveBid: q.bid,
          liveAsk: q.ask,
          triggerR,
          instrument: inst,
        });
        if (!evalRes.shouldTrigger || evalRes.newStopLossPrice === null) continue;

        if (evalRes.closeUnits >= 1) {
          await this.oandaFetch(`/trades/${encodeURIComponent(tradeId)}/close`, {
            method: "PUT",
            body: JSON.stringify({ units: String(evalRes.closeUnits) }),
          });
        }

        await this.oandaFetch(`/trades/${encodeURIComponent(tradeId)}/orders`, {
          method: "PUT",
          body: JSON.stringify({
            stopLoss: {
              price: evalRes.newStopLossPrice.toFixed(decimals),
              timeInForce: "GTC",
            },
          }),
        });

        this.partialBeTakenTradeIds.add(tradeId);
        managedIds.push(tradeId);
        this.logger.info("Executed 50% Partial TP & moved SL to Breakeven", {
          instrument: inst,
          tradeId,
          side,
          triggerR,
          closedUnits: evalRes.closeUnits,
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

  public async closeOpenGoldPosition(): Promise<{
    closed: boolean;
    paused_auto_trade: boolean;
    closed_trade_ids: string[];
    cancelled_order_ids: string[];
    failed: Array<{ id: string; kind: "trade" | "order"; error: string }>;
    message: string;
  }> {
    // Pause auto-trade FIRST so the 15m scanner cannot immediately reopen a position!
    this.pauseAutoTrade();

    if (!this.isPracticeConfigured()) {
      return {
        closed: false,
        paused_auto_trade: true,
        closed_trade_ids: [],
        cancelled_order_ids: [],
        failed: [],
        message: "Auto-trade paused. Broker credentials are not configured.",
      };
    }
    const [openRes, pendRes] = await Promise.all([
      this.oandaFetch("/openTrades"),
      this.oandaFetch("/pendingOrders"),
    ]);
    const trades: any[] = Array.isArray(openRes?.trades) ? openRes.trades : [];
    const pending: any[] = Array.isArray(pendRes?.orders) ? pendRes.orders : [];
    const ruleTrades = trades.filter((t) => RULE_INSTRUMENTS.has(String(t?.instrument ?? "")));
    const ruleLimits = pending.filter(
      (o) => RULE_INSTRUMENTS.has(String(o?.instrument ?? "")) && o?.type === "LIMIT"
    );

    const closedTradeIds: string[] = [];
    const cancelledOrderIds: string[] = [];
    const failed: Array<{ id: string; kind: "trade" | "order"; error: string }> = [];

    for (const tr of ruleTrades) {
      const id = String(tr.id);
      try {
        await this.oandaFetch(`/trades/${encodeURIComponent(id)}/close`, {
          method: "PUT",
          body: JSON.stringify({ units: "ALL" }),
        });
        closedTradeIds.push(id);
      } catch (err) {
        failed.push({ id, kind: "trade", error: err instanceof Error ? err.message : "Close failed" });
      }
    }
    for (const ord of ruleLimits) {
      const id = String(ord.id);
      try {
        await this.oandaFetch(`/orders/${encodeURIComponent(id)}/cancel`, {
          method: "PUT",
        });
        cancelledOrderIds.push(id);
      } catch (err) {
        failed.push({ id, kind: "order", error: err instanceof Error ? err.message : "Cancel failed" });
      }
    }
    const msg =
      ruleTrades.length === 0 && ruleLimits.length === 0
        ? "Auto-trade paused. No open positions or pending orders were found on your broker account."
        : `Auto-trade paused. Closed ${closedTradeIds.length}/${ruleTrades.length} position(s) and cancelled ${cancelledOrderIds.length}/${ruleLimits.length} pending order(s)${
            failed.length > 0 ? ` (${failed.length} failed — check broker directly)` : ""
          }.`;
    this.logger.info(msg, { closedTradeIds, cancelledOrderIds, failed });
    return {
      closed: failed.length === 0 && (closedTradeIds.length > 0 || cancelledOrderIds.length > 0),
      paused_auto_trade: true,
      closed_trade_ids: closedTradeIds,
      cancelled_order_ids: cancelledOrderIds,
      failed,
      message: msg,
    };
  }

  public async getMultiPairOverview(): Promise<{
    configured: boolean;
    is_demo: boolean;
    enabled: boolean;
    risk_pct: number;
    config_version: number;
    max_open_trades_per_pair: number;
    max_open_trades: number;
    health: {
      account_ok: boolean;
      pricing_ok: boolean;
      positions_ok: boolean;
    };
    account: OandaAccountSummary | null;
    money_at_risk_account_ccy: number | null;
    money_at_risk_pct: number | null;
    prices: {
      XAU_USD: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null;
      EUR_USD: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      GBP_JPY: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      USD_JPY: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      NAS100_USD: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null;
    };
    open_trades: Array<{
      id: string;
      instrument: string;
      side: "BUY" | "SELL";
      units: number;
      entry_price: number;
      stop_loss: number | null;
      take_profit: number | null;
      unrealized_pl: number;
      open_time: string;
      system: string;
      partial_tp_r: number | null;
    }> | null;
    pending_limits: Array<{
      id: string;
      instrument: string;
      side: "BUY" | "SELL";
      units: number;
      price: number;
      gtd_time: string | null;
    }> | null;
    recent_executions: Array<DemoExecutionRow & { symbol?: string }>;
  }> {
    const snap = await this.getAccountSnapshot();
    const accountOk = snap !== null;
    const metaMap = loadTradeMeta();
    let xauPx: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null = null;
    let eurPx: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null = null;
    let gjPx: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null = null;
    let ujPx: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null = null;
    let nasPx: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null = null;
    let pricingOk = false;
    let positionsOk = false;
    let openTradesOut: Array<any> | null = null;
    let pendingOut: Array<any> | null = null;

    if (this.isPracticeConfigured()) {
      const [pRes, tSet, oSet] = await Promise.all([
        this.getLivePrices(),
        this.oandaFetch("/openTrades").then(
          (value) => ({ status: "fulfilled" as const, value }),
          (reason) => ({ status: "rejected" as const, reason })
        ),
        this.oandaFetch("/pendingOrders").then(
          (value) => ({ status: "fulfilled" as const, value }),
          (reason) => ({ status: "rejected" as const, reason })
        ),
      ]);

      if (pRes.ok) {
        pricingOk = true;
        xauPx = pRes.prices.XAU_USD;
        eurPx = pRes.prices.EUR_USD;
        gjPx = pRes.prices.GBP_JPY;
        ujPx = pRes.prices.USD_JPY;
        nasPx = pRes.prices.NAS100_USD;
      }

      if (tSet.status === "fulfilled" && oSet.status === "fulfilled") {
        positionsOk = true;
        openTradesOut = [];
        pendingOut = [];
        for (const tr of Array.isArray(tSet.value?.trades) ? tSet.value.trades : []) {
          if (!RULE_INSTRUMENTS.has(String(tr?.instrument ?? ""))) continue;
          const units = Number(tr.currentUnits ?? 0);
          const tid = String(tr.id);
          openTradesOut.push({
            id: tid,
            instrument: String(tr.instrument),
            side: units >= 0 ? "BUY" : "SELL",
            units: Math.abs(units),
            entry_price: Number(tr.price ?? 0),
            stop_loss: tr.stopLossOrder?.price ? Number(tr.stopLossOrder.price) : null,
            take_profit: tr.takeProfitOrder?.price ? Number(tr.takeProfitOrder.price) : null,
            unrealized_pl: Number(tr.unrealizedPL ?? 0),
            open_time: String(tr.openTime ?? ""),
            system: metaMap[tid]?.system ?? "RULE_ENGINE",
            partial_tp_r: metaMap[tid]?.partialTpR ?? null,
          });
        }
        for (const ord of Array.isArray(oSet.value?.orders) ? oSet.value.orders : []) {
          if (!RULE_INSTRUMENTS.has(String(ord?.instrument ?? "")) || ord?.type !== "LIMIT") continue;
          const units = Number(ord.units ?? 0);
          pendingOut.push({
            id: String(ord.id),
            instrument: String(ord.instrument),
            side: units >= 0 ? "BUY" : "SELL",
            units: Math.abs(units),
            price: Number(ord.price ?? 0),
            gtd_time: ord.gtdTime ? String(ord.gtdTime) : null,
          });
        }
      }
    }

    // Compute real money at risk right now from open trades (in account currency)
    let moneyAtRiskCcy: number | null = null;
    let moneyAtRiskPct: number | null = null;
    if (accountOk && positionsOk && snap && openTradesOut) {
      let totalRiskUsd = 0;
      const ujMid = ujPx ? (ujPx.bid + ujPx.ask) / 2 : 155;
      for (const tr of openTradesOut) {
        if (tr.stop_loss === null) continue;
        // If SL is already moved to breakeven (past entry in profit direction), risk is 0
        const adverseDist =
          tr.side === "BUY"
            ? Math.max(0, tr.entry_price - tr.stop_loss)
            : Math.max(0, tr.stop_loss - tr.entry_price);
        if (tr.instrument === "GBP_JPY" || tr.instrument === "USD_JPY") {
          totalRiskUsd += (adverseDist * tr.units) / Math.max(ujMid, 50);
        } else {
          totalRiskUsd += adverseDist * tr.units;
        }
      }
      const usdPerCcy = await this.getUsdPerAccountCurrency(snap.currency);
      if (usdPerCcy && usdPerCcy > 0) {
        moneyAtRiskCcy = Math.round((totalRiskUsd / usdPerCcy) * 100) / 100;
        moneyAtRiskPct = snap.nav > 0 ? Math.round((moneyAtRiskCcy / snap.nav) * 1000) / 10 : 0;
      }
    }

    const recentExecs: Array<DemoExecutionRow & { symbol?: string }> = loadLocalExecutions().slice(0, 25);

    return {
      configured: this.isPracticeConfigured(),
      is_demo: this.cfg.OANDA_ENV === "practice",
      enabled: this.enabled,
      risk_pct: this.riskPct,
      config_version: this.configVersion,
      max_open_trades_per_pair: this.maxOpenTrades,
      max_open_trades: this.maxOpenTrades,
      health: {
        account_ok: accountOk,
        pricing_ok: pricingOk,
        positions_ok: positionsOk,
      },
      account: snap,
      money_at_risk_account_ccy: moneyAtRiskCcy,
      money_at_risk_pct: moneyAtRiskPct,
      prices: { XAU_USD: xauPx, EUR_USD: eurPx, GBP_JPY: gjPx, USD_JPY: ujPx, NAS100_USD: nasPx },
      open_trades: openTradesOut,
      pending_limits: pendingOut,
      recent_executions: recentExecs,
    };
  }

  private async recordExecution(entry: {
    prediction_id: string;
    symbol?: "XAU/USD" | "EUR/USD" | "GBP/JPY" | "USD/JPY" | "NAS100";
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
    const existing = loadLocalExecutions();
    if (existing.some((r) => r.prediction_id === entry.prediction_id)) return;
    const row: LocalExecRecord = {
      id: `exec-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      prediction_id: entry.prediction_id,
      symbol: entry.symbol ?? "XAU/USD",
      direction: entry.direction,
      units: entry.units,
      entry_price: entry.entry_price,
      stop_loss: entry.stop_loss,
      take_profit: entry.take_profit,
      risk_pct: this.riskPct,
      account_nav_before: entry.account_nav_before,
      oanda_order_id: entry.oanda_order_id ?? null,
      oanda_trade_id: entry.oanda_trade_id ?? null,
      status: entry.status,
      reason: entry.reason,
      created_at: new Date().toISOString(),
    };
    saveLocalExecutions([row, ...existing]);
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
    const startVersion = this.configVersion;
    if (!this.isPracticeConfigured()) {
      return { executed: false, status: "NOT_CONFIGURED", reason: "OANDA practice credentials not configured." };
    }
    if (!pred || (pred.decision !== "BUY" && pred.decision !== "SELL") || !pred.trade_setup) {
      return { executed: false, status: "NO_SIGNAL", reason: "Latest prediction is NO_TRADE." };
    }
    const predId = String(pred.id || `sig-${Date.now()}`);
    const setup = pred.trade_setup;

    // Local idempotency check (zero Supabase egress!)
    const prevLocal = loadLocalExecutions().find((r) => r.prediction_id === predId);
    if (prevLocal) {
      return {
        executed: false,
        status: "ALREADY_PROCESSED",
        reason: `Signal ${predId} already processed (${prevLocal.status}).`,
      };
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

    const instrument: RuleInstrument = normalizeRuleInstrument(pred.instrument);
    const isEur = instrument === "EUR_USD";
    const isJpy = instrument === "GBP_JPY" || instrument === "USD_JPY";
    const isNas = instrument === "NAS100_USD";
    const symbolDisplay = displaySymbol(instrument);
    const decimals = instrumentDecimals(instrument);
    const orderType: "MARKET" | "LIMIT" = pred.order_type === "LIMIT" && Number(pred.limit_price) > 0 ? "LIMIT" : "MARKET";

    // Strict Max 1 concurrent open trade (or pending limit order) PER PAIR across all 5 markets
    let openPairCount = 0;
    try {
      const [openTradesRes, pendingOrdersRes] = await Promise.all([
        this.oandaFetch("/openTrades"),
        this.oandaFetch("/pendingOrders"),
      ]);
      const openTrades: any[] = Array.isArray(openTradesRes?.trades) ? openTradesRes.trades : [];
      const pendingOrders: any[] = Array.isArray(pendingOrdersRes?.orders) ? pendingOrdersRes.orders : [];
      const openPairTrades = openTrades.filter((t) => t?.instrument === instrument).length;
      const pendingPairLimits = pendingOrders.filter(
        (o) => o?.instrument === instrument && o?.type === "LIMIT"
      ).length;
      openPairCount = openPairTrades + pendingPairLimits;
    } catch {
      openPairCount = instrument === "XAU_USD" && snap.openPosition ? 1 : 0;
    }
    if (openPairCount >= this.maxOpenTrades) {
      const reason = `Skipped: ${openPairCount} active ${instrument} trade/limit already open (Max ${this.maxOpenTrades} per pair).`;
      await this.recordExecution({
        prediction_id: predId,
        symbol: symbolDisplay,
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

    // Risk sizing (convert JPY quote to USD via live USD_JPY rate for exact GBP_JPY & USD_JPY sizing!)
    const slDistRaw = Math.abs(setup.entry_price - setup.stop_loss);
    let slDistUsd = slDistRaw;
    let estCostUsd = isEur
      ? 0.00014
      : isNas
      ? 2.0
      : (this.cfg.ASSUMED_SPREAD_USD || 0.35) + 0.15;
    if (isJpy) {
      let usdJpy = 0;
      try {
        const jpyRes = await this.oandaFetch("/pricing?instruments=USD_JPY");
        const p0 = Array.isArray(jpyRes?.prices) ? jpyRes.prices[0] : null;
        const b = Number(p0?.bids?.[0]?.price ?? 0);
        const a = Number(p0?.asks?.[0]?.price ?? 0);
        if (b > 0 && a > 0) usdJpy = (b + a) / 2;
      } catch {
        // handled below
      }
      if (!(usdJpy > 50 && usdJpy < 300)) {
        const reason = `Missing valid USD_JPY conversion rate for ${instrument} sizing — skipping safely.`;
        await this.recordExecution({
          prediction_id: predId,
          symbol: symbolDisplay,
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
      slDistUsd = slDistRaw / usdJpy;
      estCostUsd = (instrument === "GBP_JPY" ? 0.035 : 0.014) / usdJpy;
    }

    const usdPerAccountCcy = await this.getUsdPerAccountCurrency(snap.currency);
    const riskMult =
      typeof setup.risk_multiplier === "number" && setup.risk_multiplier > 0 && setup.risk_multiplier <= 2.0
        ? setup.risk_multiplier
        : 1.0;
    const effectiveRiskPct = this.riskPct * riskMult;
    const sizing = calculatePracticePositionUnits({
      accountNav: snap.nav,
      accountCurrency: snap.currency,
      usdPerAccountCurrency: usdPerAccountCcy,
      riskPct: effectiveRiskPct,
      slDistanceUsd: slDistUsd,
      estimatedCostUsdPerOz: estCostUsd,
    });
    if (!sizing.ok || sizing.units < 1) {
      await this.recordExecution({
        prediction_id: predId,
        symbol: symbolDisplay,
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
    const maxUnitsCap = isEur || isJpy
      ? this.maxPositionUnitsEur
      : isNas
      ? this.maxPositionUnitsNas
      : this.maxPositionUnitsGold;
    const scaledCap = Math.max(1, Math.round(maxUnitsCap * riskMult));
    const absUnits = Math.min(sizing.units, scaledCap);
    const signedUnits = pred.decision === "BUY" ? absUnits : -absUnits;

    const orderPayload: Record<string, any> = {
      type: orderType,
      instrument,
      units: String(signedUnits),
      positionFill: "DEFAULT",
      stopLossOnFill: {
        price: setup.stop_loss.toFixed(decimals),
        timeInForce: "GTC",
      },
      takeProfitOnFill: {
        price: setup.take_profit_1.toFixed(decimals),
        timeInForce: "GTC",
      },
    };
    if (orderType === "MARKET") {
      orderPayload.timeInForce = "FOK";
    } else {
      orderPayload.price = Number(pred.limit_price ?? setup.entry_price).toFixed(decimals);
      orderPayload.timeInForce = "GTD";
      const gtdHours = Math.max(1, Number(pred.gtd_hours ?? 4));
      orderPayload.gtdTime = new Date(Date.now() + gtdHours * 3600_000).toISOString();
    }

    // Final synchronous gate right before POST /orders (zero awaits between here and submission):
    // guarantees a Pause, Emergency Close, or Risk change mid-flight ALWAYS aborts the order!
    if (!this.enabled || this.configVersion !== startVersion) {
      const reason =
        "Aborted before order submission: auto-trade was paused or settings changed mid-flight.";
      this.logger.warn(reason, { predId, instrument });
      return { executed: false, status: "SKIPPED", reason };
    }

    try {
      const res = await this.oandaFetch("/orders", {
        method: "POST",
        body: JSON.stringify({ order: orderPayload }),
      });
      const fill = res?.orderFillTransaction;
      const create = res?.orderCreateTransaction;
      const cancel = res?.orderCancelTransaction;

      if (fill || (orderType === "LIMIT" && create && !cancel)) {
        const isFilledNow = Boolean(fill);
        const orderId = String(fill?.id ?? create?.id ?? "");
        const tradeId = String(fill?.tradeOpened?.tradeID ?? create?.id ?? "");
        const execPx = Number(fill?.price ?? pred.limit_price ?? setup.entry_price);
        const sysLabel = pred.system || "15SYS_RULE";
        const unitLabel = isEur
          ? `${absUnits.toLocaleString()} EUR`
          : instrument === "GBP_JPY"
          ? `${absUnits.toLocaleString()} GBP`
          : instrument === "USD_JPY"
          ? `${absUnits.toLocaleString()} USD`
          : isNas
          ? `${absUnits.toLocaleString()} NAS100`
          : `${absUnits} oz`;
        const partialR = Number(pred.partial_tp_r ?? 0.70);
        const maxHoldH = Number(pred.max_hold_hours ?? (isEur || isJpy || isNas ? 72 : 24));

        // Persist per-trade Partial TP & Time-Stop metadata for live manager
        if (tradeId) {
          const metaMap = loadTradeMeta();
          metaMap[tradeId] = {
            system: sysLabel,
            instrument,
            partialTpR: partialR,
            maxHoldMinutes: Math.round(maxHoldH * 60),
            openedAt: new Date().toISOString(),
          };
          saveTradeMeta(metaMap);
        }

        const actionTag = isFilledNow ? "FILLED" : `LIMIT PLACED (${pred.gtd_hours ?? 4}h GTD)`;
        const reason = `[${sysLabel}] ${actionTag} ${pred.decision} ${instrument} ${unitLabel} @ ${execPx.toFixed(decimals)} (SL ${setup.stop_loss.toFixed(decimals)} / TP ${setup.take_profit_1.toFixed(decimals)} | 50% @ +${partialR}R + BE | ${effectiveRiskPct.toFixed(1)}% risk).`;

        await this.recordExecution({
          prediction_id: predId,
          symbol: symbolDisplay,
          direction: pred.decision,
          units: signedUnits,
          entry_price: execPx,
          stop_loss: setup.stop_loss,
          take_profit: setup.take_profit_1,
          account_nav_before: snap.nav,
          oanda_order_id: orderId,
          oanda_trade_id: tradeId,
          status: "FILLED",
          reason,
          raw_response: res,
        });
        this.logger.info("6-System OANDA Practice Demo trade executed", {
          system: sysLabel,
          instrument,
          orderType,
          direction: pred.decision,
          units: signedUnits,
          orderId,
          tradeId,
        });

        // Alert phone ONLY when a real trade is made!
        try {
          const alertCfg = loadAlertsConfig();
          if (alertCfg.enabled) {
            const title = `TRADE ${actionTag}: ${pred.decision} ${instrument} (${sysLabel})`;
            const body = [
              `System: ${sysLabel}`,
              `Pair: ${instrument} (${pred.decision} - ${orderType})`,
              `Entry: ${execPx.toFixed(decimals)} | Size: ${unitLabel} (${effectiveRiskPct.toFixed(1)}% risk)`,
              `SL: ${setup.stop_loss.toFixed(decimals)} | Full TP: ${setup.take_profit_1.toFixed(decimals)}`,
              `Auto-Manage: 50% Partial @ +${partialR}R + Breakeven | Max Hold: ${maxHoldH}h`,
              pred.reason ? `Rule: ${pred.reason}` : "",
            ]
              .filter(Boolean)
              .join("\n");
            await deliverPhoneNotification(alertCfg, title, body, "high");
          }
        } catch (alertErr) {
          this.logger.warn("Trade execution phone alert failed (non-fatal)", {
            error: alertErr instanceof Error ? alertErr.message : "unknown",
          });
        }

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
    const startVersion = this.configVersion;
    if (this.inFlight) {
      return { executed: false, status: "BUSY", reason: "Execution check already running." };
    }
    if (!this.isPracticeConfigured()) {
      return { executed: false, status: "NOT_CONFIGURED", reason: "OANDA practice credentials not configured." };
    }
    this.inFlight = true;
    try {
      // Server-side freshness check: refuse to scan/open new trades if broker pricing is unreachable
      try {
        const pxRes = await this.oandaFetch("/pricing?instruments=XAU_USD,EUR_USD,GBP_JPY,USD_JPY,NAS100_USD");
        if (!Array.isArray(pxRes?.prices) || pxRes.prices.length === 0) {
          return { executed: false, status: "STALE", reason: "Skipped scan: broker pricing returned empty." };
        }
      } catch {
        return { executed: false, status: "STALE", reason: "Skipped scan: broker pricing is unreachable." };
      }

      // Enforce per-trade time-stop (24h/48h/72h) before evaluating any new entry
      await this.enforceTimeStopIfExpired();

      // Run Audited 6-System Pure Rule-Based Evaluator (Gold + EUR/USD, Zero ML)
      const { stdout } = await execFileAsync(PYTHON_BIN, [EVALUATOR_SCRIPT], {
        cwd: NEXT_CANDLE_DIR,
        env: {
          ...process.env,
          PYTHONPATH: NEXT_CANDLE_DIR,
          OANDA_API_TOKEN: this.cfg.OANDA_API_TOKEN ?? "",
        },
        timeout: 45_000,
        maxBuffer: 4 * 1024 * 1024,
      });

      const parsed = JSON.parse(stdout.trim());
      if (!parsed?.ok) {
        return { executed: false, status: "ERROR", reason: String(parsed?.error ?? "Rule evaluator failed.") };
      }

      const candidates: any[] = Array.isArray(parsed.all_candidates)
        ? parsed.all_candidates
        : parsed.signal
        ? [parsed.signal]
        : [];
      if (candidates.length === 0) {
        return {
          executed: false,
          status: "NO_SIGNAL",
          reason: `No rule signal on latest closed bars (Gold 4H: ${parsed.h4_gold_trend ?? "?"}).`,
        };
      }

      // Take at most 1 highest-priority candidate PER PAIR across all 5 markets
      const bestPerPair = new Map<string, any>();
      for (const c of candidates) {
        const inst: RuleInstrument = normalizeRuleInstrument(c?.instrument);
        if (!bestPerPair.has(inst)) {
          bestPerPair.set(inst, c);
        }
      }

      let lastResult: { executed: boolean; status: string; reason: string; order_id?: string } = {
        executed: false,
        status: "NO_SIGNAL",
        reason: "No candidate executed.",
      };
      const summaries: string[] = [];
      let anyExecuted = false;
      for (const sig of bestPerPair.values()) {
        const inst: RuleInstrument = normalizeRuleInstrument(sig.instrument);
        const payload: LiveSignalPayload = {
          id: String(sig.id),
          system: String(sig.system),
          instrument: inst,
          decision: sig.decision,
          order_type: sig.order_type === "LIMIT" ? "LIMIT" : "MARKET",
          limit_price: sig.limit_price ?? null,
          gtd_hours: sig.gtd_hours ?? null,
          partial_tp_r: Number(sig.partial_tp_r ?? 0.70),
          max_hold_hours: Number(sig.max_hold_hours ?? 24),
          reason: String(sig.reason ?? ""),
          trade_setup: {
            direction: sig.decision,
            entry_price: Number(sig.entry_price),
            stop_loss: Number(sig.stop_loss),
            take_profit_1: Number(sig.take_profit),
            risk_multiplier: Number(sig.risk_multiplier ?? 1.0),
          },
        };
        const res = await this.executeSignal(payload);
        lastResult = res;
        if (res.executed) anyExecuted = true;
        summaries.push(`${payload.instrument}: ${res.status} (${res.reason})`);
      }
      return {
        executed: anyExecuted,
        status: anyExecuted ? "FILLED" : lastResult.status,
        reason: summaries.join(" | "),
        order_id: lastResult.order_id,
      };
    } catch (err) {
      return {
        executed: false,
        status: "ERROR",
        reason: err instanceof Error ? this.logger.redact(err.message) : "Failed to run 6-System Rule Evaluator.",
      };
    } finally {
      this.inFlight = false;
    }
  }

  /** Keep the shared live-prices cache hot directly from OANDA's real-time HTTP stream. */
  public ingestStreamTick(tick: {
    instrument: "XAU_USD" | "EUR_USD" | "GBP_JPY" | "USD_JPY" | "NAS100_USD";
    bid: number;
    ask: number;
    tradeable: boolean;
    providerTimestamp: string;
  }): void {
    if (!this.livePricesCache) {
      this.livePricesCache = {
        ts: Date.now(),
        prices: { XAU_USD: null, EUR_USD: null, GBP_JPY: null, USD_JPY: null, NAS100_USD: null },
      };
    }
    const parsedTime = Date.parse(tick.providerTimestamp);
    const tickAgeMs = Number.isFinite(parsedTime) ? Math.max(0, Date.now() - parsedTime) : 0;
    const p = this.livePricesCache.prices;
    if (tick.instrument === "XAU_USD") {
      p.XAU_USD = { bid: tick.bid, ask: tick.ask, spread: Math.round((tick.ask - tick.bid) * 100) / 100, tradeable: tick.tradeable, tick_age_ms: tickAgeMs };
    } else if (tick.instrument === "EUR_USD") {
      p.EUR_USD = { bid: tick.bid, ask: tick.ask, spreadPips: Math.round((tick.ask - tick.bid) * 100_000) / 10, tradeable: tick.tradeable, tick_age_ms: tickAgeMs };
    } else if (tick.instrument === "GBP_JPY") {
      p.GBP_JPY = { bid: tick.bid, ask: tick.ask, spreadPips: Math.round((tick.ask - tick.bid) * 1_000) / 10, tradeable: tick.tradeable, tick_age_ms: tickAgeMs };
    } else if (tick.instrument === "USD_JPY") {
      p.USD_JPY = { bid: tick.bid, ask: tick.ask, spreadPips: Math.round((tick.ask - tick.bid) * 1_000) / 10, tradeable: tick.tradeable, tick_age_ms: tickAgeMs };
    } else if (tick.instrument === "NAS100_USD") {
      p.NAS100_USD = { bid: tick.bid, ask: tick.ask, spread: Math.round((tick.ask - tick.bid) * 10) / 10, tradeable: tick.tradeable, tick_age_ms: tickAgeMs };
    }
    // Only refresh cache timestamp when all 5 pairs have been populated so initial cold-start still fetches the full set.
    if (p.XAU_USD && p.EUR_USD && p.GBP_JPY && p.USD_JPY && p.NAS100_USD) {
      this.livePricesCache.ts = Date.now();
    }
  }

  /** Shared 1.2s deduplicated OANDA pricing fetcher so Overview + Chart never rate-limit OANDA. */
  public async getLivePrices(): Promise<{
    ok: boolean;
    prices: {
      XAU_USD: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null;
      EUR_USD: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      GBP_JPY: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      USD_JPY: { bid: number; ask: number; spreadPips: number; tradeable: boolean; tick_age_ms: number | null } | null;
      NAS100_USD: { bid: number; ask: number; spread: number; tradeable: boolean; tick_age_ms: number | null } | null;
    };
  }> {
    const empty = { XAU_USD: null, EUR_USD: null, GBP_JPY: null, USD_JPY: null, NAS100_USD: null };
    if (!this.isPracticeConfigured()) {
      return { ok: false, prices: empty };
    }
    const now = Date.now();
    if (this.livePricesCache && now - this.livePricesCache.ts < 1_200) {
      return { ok: true, prices: this.livePricesCache.prices };
    }
    if (!this.livePricesInFlight) {
      this.livePricesInFlight = (async () => {
        try {
          const serverNowMs = Date.now();
          const pRes = await this.oandaFetch("/pricing?instruments=XAU_USD,EUR_USD,GBP_JPY,USD_JPY,NAS100_USD");
          if (!Array.isArray(pRes?.prices)) return false;
          const next: NonNullable<OandaDemoTrader["livePricesCache"]>["prices"] = { ...empty };
          for (const p of pRes.prices) {
            const bid = Number(p?.bids?.[0]?.price ?? 0);
            const ask = Number(p?.asks?.[0]?.price ?? 0);
            if (!(bid > 0 && ask > 0)) continue;
            const tradeable = Boolean(p?.tradeable ?? (p?.status === "tradeable"));
            const parsedTime = p?.time ? Date.parse(String(p.time)) : NaN;
            const tickAgeMs = Number.isFinite(parsedTime) ? Math.max(0, serverNowMs - parsedTime) : null;
            if (p.instrument === "XAU_USD") {
              next.XAU_USD = { bid, ask, spread: Math.round((ask - bid) * 100) / 100, tradeable, tick_age_ms: tickAgeMs };
            } else if (p.instrument === "EUR_USD") {
              next.EUR_USD = { bid, ask, spreadPips: Math.round((ask - bid) * 100_000) / 10, tradeable, tick_age_ms: tickAgeMs };
            } else if (p.instrument === "GBP_JPY") {
              next.GBP_JPY = { bid, ask, spreadPips: Math.round((ask - bid) * 1_000) / 10, tradeable, tick_age_ms: tickAgeMs };
            } else if (p.instrument === "USD_JPY") {
              next.USD_JPY = { bid, ask, spreadPips: Math.round((ask - bid) * 1_000) / 10, tradeable, tick_age_ms: tickAgeMs };
            } else if (p.instrument === "NAS100_USD") {
              next.NAS100_USD = { bid, ask, spread: Math.round((ask - bid) * 10) / 10, tradeable, tick_age_ms: tickAgeMs };
            }
          }
          this.livePricesCache = { ts: Date.now(), prices: next };
          return true;
        } catch {
          return false;
        } finally {
          this.livePricesInFlight = null;
        }
      })();
    }
    const ok = await this.livePricesInFlight;
    if (ok && this.livePricesCache) {
      return { ok: true, prices: this.livePricesCache.prices };
    }
    // If transient OANDA error but cache is still < 10s old, serve cache gracefully
    if (this.livePricesCache && Date.now() - this.livePricesCache.ts < 10_000) {
      return { ok: true, prices: this.livePricesCache.prices };
    }
    return { ok: false, prices: empty };
  }

  /** Fetch live OANDA Practice OHLC candles for the Chart tab (5m -> W). */
  public async getChartCandles(
    rawInstrument: string,
    rawTf: string
  ): Promise<{
    ok: boolean;
    instrument: RuleInstrument;
    tf: string;
    candles: Array<{ t: number; o: number; h: number; l: number; c: number }>;
    error?: string;
  }> {
    const mapInst: Record<string, RuleInstrument> = {
      XAUUSD: "XAU_USD",
      XAU_USD: "XAU_USD",
      EURUSD: "EUR_USD",
      EUR_USD: "EUR_USD",
      GBPJPY: "GBP_JPY",
      GBP_JPY: "GBP_JPY",
      USDJPY: "USD_JPY",
      USD_JPY: "USD_JPY",
      NAS100: "NAS100_USD",
      NAS100_USD: "NAS100_USD",
    };
    const inst = mapInst[rawInstrument.toUpperCase().replace("/", "_")] ?? "XAU_USD";
    const mapGran: Record<string, string> = {
      "5m": "M5",
      "15m": "M15",
      "30m": "M30",
      "1h": "H1",
      "4h": "H4",
      D: "D",
      W: "W",
    };
    const gran = mapGran[rawTf] ?? "H1";
    if (!this.isPracticeConfigured()) {
      return { ok: false, instrument: inst, tf: rawTf, candles: [], error: "Broker not configured." };
    }
    const token = this.cfg.OANDA_API_TOKEN?.trim() ?? "";
    const url = `${OANDA_PRACTICE_BASE}/instruments/${inst}/candles?granularity=${gran}&count=1500&price=M`;
    try {
      const res = await fetch(url, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: "application/json",
        },
        signal: AbortSignal.timeout(12_000),
      });
      if (!res.ok) {
        return { ok: false, instrument: inst, tf: rawTf, candles: [], error: `OANDA HTTP ${res.status}` };
      }
      const json: any = await res.json();
      const candles = (Array.isArray(json?.candles) ? json.candles : [])
        .map((item: any) => {
          const mid = item?.mid;
          if (!mid) return null;
          return {
            t: Date.parse(String(item.time)),
            o: Number(mid.o),
            h: Number(mid.h),
            l: Number(mid.l),
            c: Number(mid.c),
          };
        })
        .filter((k: any) => k && Number.isFinite(k.t) && Number.isFinite(k.c));
      return { ok: true, instrument: inst, tf: rawTf, candles };
    } catch (err) {
      return {
        ok: false,
        instrument: inst,
        tf: rawTf,
        candles: [],
        error: err instanceof Error ? this.logger.redact(err.message) : "Failed to fetch candles.",
      };
    }
  }

  private chartRulesCache = new Map<string, { ts: number; data: any }>();

  /** Read-only Chart Rule & 80%+ Near-Miss Highlights for any of the 5 Aurum markets. */
  public async getChartRuleHighlights(rawInstrument: string): Promise<any> {
    const mapInst: Record<string, string> = {
      XAUUSD: "XAU_USD",
      XAU_USD: "XAU_USD",
      EURUSD: "EUR_USD",
      EUR_USD: "EUR_USD",
      GBPJPY: "GBP_JPY",
      GBP_JPY: "GBP_JPY",
      USDJPY: "USD_JPY",
      USD_JPY: "USD_JPY",
      NAS100: "NAS100_USD",
      NAS100_USD: "NAS100_USD",
    };
    const inst = mapInst[rawInstrument.toUpperCase().replace("/", "_")] ?? "XAU_USD";
    const now = Date.now();
    const cached = this.chartRulesCache.get(inst);
    if (cached && now - cached.ts < 60_000) {
      return cached.data;
    }
    if (!this.isPracticeConfigured()) {
      return { ok: false, symbol: inst, markers: [], zones: [], error: "Broker not configured." };
    }
    const scriptPath = path.resolve(NEXT_CANDLE_DIR, "src", "zones", "chart_rule_scanner.py");
    try {
      const { stdout } = await execFileAsync(PYTHON_BIN, [scriptPath, "--symbol", inst, "--bars", "1400"], {
        cwd: NEXT_CANDLE_DIR,
        env: {
          ...process.env,
          PYTHONPATH: NEXT_CANDLE_DIR,
          OANDA_API_TOKEN: this.cfg.OANDA_API_TOKEN?.trim() ?? "",
        },
        timeout: 25_000,
        maxBuffer: 4 * 1024 * 1024,
      });
      const parsed = JSON.parse(stdout.trim());
      if (parsed?.ok) {
        this.chartRulesCache.set(inst, { ts: Date.now(), data: parsed });
      }
      return parsed;
    } catch (err) {
      return {
        ok: false,
        symbol: inst,
        markers: [],
        zones: [],
        error: err instanceof Error ? this.logger.redact(err.message) : "Rule scanner failed.",
      };
    }
  }

  /** Read-only 4-Timeframe Gold ML Outlook (15m / 30m / 1H / 4H). Never places or vetoes trades. */
  public async getGoldMlOutlook(forceRefresh = false): Promise<any> {
    const now = Date.now();
    if (!forceRefresh && this.mlOutlookCache && now - this.mlOutlookCache.ts < 90_000) {
      return this.mlOutlookCache.data;
    }
    if (!this.isPracticeConfigured()) {
      return { ok: false, error: "OANDA Practice credentials not configured." };
    }
    try {
      const { stdout } = await execFileAsync(PYTHON_BIN, [GOLD_ML_OUTLOOK_SCRIPT], {
        cwd: NEXT_CANDLE_DIR,
        env: {
          ...process.env,
          PYTHONPATH: NEXT_CANDLE_DIR,
          OANDA_API_TOKEN: this.cfg.OANDA_API_TOKEN ?? "",
        },
        timeout: 45_000,
        maxBuffer: 2 * 1024 * 1024,
      });
      const parsed = JSON.parse(stdout.trim());
      if (parsed?.ok) {
        this.mlOutlookCache = { ts: now, data: parsed };
      }
      return parsed;
    } catch (err) {
      return {
        ok: false,
        error: err instanceof Error ? this.logger.redact(err.message) : "Failed to compute Gold 4-TF ML outlook.",
      };
    }
  }
}
