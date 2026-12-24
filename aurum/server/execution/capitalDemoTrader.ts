import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import type { Pool } from "pg";
import type { AppConfig, Logger } from "../config/index.ts";
import type { ContextService } from "../context/index.ts";
import { deliverPhoneNotification, loadAlertsConfig } from "../api/reviewRouter.ts";
import {
  evaluatePartialTpAndBreakeven,
  MAX_HOLD_MINUTES_PARITY,
  type DemoExecutionRow,
  type LiveSignalPayload,
  type OandaAccountSummary,
} from "./oandaDemoTrader.ts";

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

const CAPITAL_DEMO_BASE = "https://demo-api-capital.backend-capital.com";
const CAPITAL_LIVE_BASE = "https://api-capital.backend-capital.com";

type RuleInstrument = "XAU_USD" | "EUR_USD" | "GBP_JPY" | "USD_JPY" | "NAS100_USD";
const RULE_INSTRUMENTS = new Set<string>(["XAU_USD", "EUR_USD", "GBP_JPY", "USD_JPY", "NAS100_USD"]);

const INST_TO_EPIC: Record<RuleInstrument, string> = {
  XAU_USD: "GOLD",
  EUR_USD: "EURUSD",
  GBP_JPY: "GBPJPY",
  USD_JPY: "USDJPY",
  NAS100_USD: "US100",
};

const EPIC_TO_INST: Record<string, RuleInstrument> = {
  GOLD: "XAU_USD",
  EURUSD: "EUR_USD",
  GBPJPY: "GBP_JPY",
  USDJPY: "USD_JPY",
  US100: "NAS100_USD",
};

const ALL_EPICS_QUERY = "GOLD,EURUSD,GBPJPY,USDJPY,US100";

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

function parseCapitalUtcMs(raw: unknown): number {
  if (!raw) return NaN;
  const s = String(raw).trim();
  if (!s) return NaN;
  const withTz = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(s) ? s : `${s}Z`;
  return Date.parse(withTz);
}

function formatCapitalGtd(date: Date): string {
  // Capital.com expects YYYY-MM-DDTHH:MM:SS (UTC, no milliseconds, no Z)
  return date.toISOString().slice(0, 19);
}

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

/**
 * Risk-based position sizer tailored for Capital.com CFD deal sizes:
 * - GOLD / US100: supports 0.1-unit increments (min 0.1)
 * - FX (EURUSD, GBPJPY, USDJPY): 100-unit increments (min 100 = 0.001 lot)
 */
function calculateCapitalDealSize(input: {
  instrument: RuleInstrument;
  accountNav: number;
  accountCurrency: string;
  usdPerAccountCurrency: number | null;
  riskPct: number;
  slDistanceUsd: number;
  estimatedCostUsd: number;
}): { ok: boolean; size: number; reason: string } {
  const ccy = (input.accountCurrency || "USD").toUpperCase().trim();
  const fx = ccy === "USD" ? 1.0 : input.usdPerAccountCurrency;
  const riskBudgetAccountCcy = input.accountNav * (input.riskPct / 100);

  if (!Number.isFinite(input.accountNav) || input.accountNav <= 0) {
    return { ok: false, size: 0, reason: "Invalid account NAV." };
  }
  if (fx === null || !Number.isFinite(fx) || fx <= 0) {
    return { ok: false, size: 0, reason: `Missing ${ccy}/USD FX conversion rate — refusing to oversize.` };
  }
  if (!Number.isFinite(input.slDistanceUsd) || input.slDistanceUsd <= 0) {
    return { ok: false, size: 0, reason: "Invalid stop-loss distance." };
  }

  const riskPerUnitUsd = input.slDistanceUsd + Math.max(0, input.estimatedCostUsd);
  const riskBudgetUsd = riskBudgetAccountCcy * fx;
  const rawSize = riskBudgetUsd / riskPerUnitUsd;

  const isFx = input.instrument === "EUR_USD" || input.instrument === "GBP_JPY" || input.instrument === "USD_JPY";
  let size: number;
  if (isFx) {
    size = Math.floor(rawSize / 100) * 100;
    if (size < 100) {
      return {
        ok: false,
        size: 0,
        reason: `Minimum Capital.com FX size (100 units) exceeds ${input.riskPct}% risk budget (${riskBudgetAccountCcy.toFixed(2)} ${ccy}).`,
      };
    }
  } else {
    size = Math.floor(rawSize * 10) / 10;
    if (size < 0.1) {
      return {
        ok: false,
        size: 0,
        reason: `Minimum Capital.com size (0.1) exceeds ${input.riskPct}% risk budget (${riskBudgetAccountCcy.toFixed(2)} ${ccy}).`,
      };
    }
  }

  return {
    ok: true,
    size,
    reason: `Sized ${size} units (${ccy}/USD=${fx.toFixed(4)}, risk budget ${riskBudgetAccountCcy.toFixed(2)} ${ccy}).`,
  };
}

export class CapitalDemoTrader {
  private readonly cfg: AppConfig;
  private readonly pool: Pool | null;
  private readonly logger: Logger;
  private readonly contextService?: ContextService;

  private enabled = false;
  private riskPct = 5.0;
  private configVersion = 1;
  private readonly maxDailyLossPct = 15.0;
  private readonly maxOpenTrades = 1;
  private readonly maxPositionUnitsGold = 500;
  private readonly maxPositionUnitsEur = 2_000_000;
  private readonly maxPositionUnitsNas = 250;
  private readonly enablePartialTpBe = true;
  private readonly maxHoldMinutes = MAX_HOLD_MINUTES_PARITY;
  private dayKey: string | null = null;
  private dayStartNav: number | null = null;
  private dailyLossTriggered = false;
  private inFlight = false;
  private readonly partialBeTakenTradeIds = new Set<string>();
  private lastTradeManageMs = 0;
  private managingTrades = false;
  private mlOutlookCache: { ts: number; data: any } | null = null;
  private chartRulesCache = new Map<string, { ts: number; data: any }>();

  // Capital.com REST v1 session state (CST + X-SECURITY-TOKEN expire after 10m inactivity)
  private sessionCst: string | null = null;
  private sessionSec: string | null = null;
  private sessionTsMs = 0;
  private sessionInFlight: Promise<{ cst: string; sec: string }> | null = null;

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
    if (this.isPracticeConfigured() && this.cfg.AUTO_TRADE_ON_BOOT) {
      this.enabled = true;
      this.logger.info(
        "Aurum Capital.com Demo Auto-Trade ARMED on boot (Max 1/pair: GOLD, EURUSD, GBPJPY, USDJPY, US100)"
      );
    }
  }

  private get capitalBaseUrl(): string {
    return this.cfg.CAPITAL_ENV === "live" ? CAPITAL_LIVE_BASE : CAPITAL_DEMO_BASE;
  }

  public isPracticeConfigured(): boolean {
    return (
      this.cfg.CAPITAL_ENV === "demo" &&
      Boolean(this.cfg.CAPITAL_API_KEY?.trim()) &&
      Boolean(this.cfg.CAPITAL_IDENTIFIER?.trim()) &&
      Boolean(this.cfg.CAPITAL_PASSWORD?.trim())
    );
  }

  private pythonCapitalEnv(): NodeJS.ProcessEnv {
    return {
      ...process.env,
      PYTHONPATH: NEXT_CANDLE_DIR,
      CAPITAL_ENV: this.cfg.CAPITAL_ENV ?? "demo",
      CAPITAL_API_KEY: this.cfg.CAPITAL_API_KEY?.trim() ?? "",
      CAPITAL_IDENTIFIER: this.cfg.CAPITAL_IDENTIFIER?.trim() ?? "",
      CAPITAL_PASSWORD: this.cfg.CAPITAL_PASSWORD?.trim() ?? "",
    };
  }

  private async ensureSession(force = false): Promise<{ cst: string; sec: string }> {
    const now = Date.now();
    if (!force && this.sessionCst && this.sessionSec && now - this.sessionTsMs < 420_000) {
      return { cst: this.sessionCst, sec: this.sessionSec };
    }
    if (this.sessionInFlight) {
      return this.sessionInFlight;
    }
    this.sessionInFlight = (async () => {
      const apiKey = this.cfg.CAPITAL_API_KEY?.trim();
      const identifier = this.cfg.CAPITAL_IDENTIFIER?.trim();
      const password = this.cfg.CAPITAL_PASSWORD?.trim();
      if (!apiKey || !identifier || !password) {
        throw new Error("CAPITAL_API_KEY, CAPITAL_IDENTIFIER, or CAPITAL_PASSWORD is not configured.");
      }
      const res = await fetch(`${this.capitalBaseUrl}/api/v1/session`, {
        method: "POST",
        headers: {
          "X-CAP-API-KEY": apiKey,
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify({
          identifier,
          password,
          encryptedPassword: false,
        }),
        signal: AbortSignal.timeout(12_000),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(String(errBody?.errorCode || `Capital.com auth HTTP ${res.status}`));
      }
      const cst = res.headers.get("CST") || res.headers.get("cst");
      const sec = res.headers.get("X-SECURITY-TOKEN") || res.headers.get("x-security-token");
      if (!cst || !sec) {
        throw new Error("Capital.com /session succeeded but did not return CST / X-SECURITY-TOKEN headers.");
      }
      this.sessionCst = cst;
      this.sessionSec = sec;
      this.sessionTsMs = Date.now();
      return { cst, sec };
    })();

    try {
      return await this.sessionInFlight;
    } finally {
      this.sessionInFlight = null;
    }
  }

  private async capitalFetch(apiPath: string, init: RequestInit = {}, retryOn401 = true): Promise<any> {
    if (this.cfg.CAPITAL_ENV !== "demo") {
      throw new Error("SAFETY LOCK: Auto-execution is strictly restricted to Capital.com demo accounts.");
    }
    const apiKey = this.cfg.CAPITAL_API_KEY?.trim();
    if (!apiKey) {
      throw new Error("CAPITAL_API_KEY is not configured.");
    }
    const { cst, sec } = await this.ensureSession(false);
    const url = `${this.capitalBaseUrl}${apiPath}`;
    const res = await fetch(url, {
      ...init,
      headers: {
        "X-CAP-API-KEY": apiKey,
        CST: cst,
        "X-SECURITY-TOKEN": sec,
        "Content-Type": "application/json",
        Accept: "application/json",
        ...(init.headers ?? {}),
      },
      signal: AbortSignal.timeout(12_000),
    });

    if (res.status === 401 && retryOn401) {
      this.sessionCst = null;
      this.sessionSec = null;
      await this.ensureSession(true);
      return this.capitalFetch(apiPath, init, false);
    }

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data?.errorCode || data?.message || `Capital.com HTTP ${res.status}`;
      throw new Error(String(msg));
    }
    return data;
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
          "Auto-Trade requires CAPITAL_ENV=demo with CAPITAL_API_KEY, CAPITAL_IDENTIFIER, and CAPITAL_PASSWORD configured."
        );
      }
      this.enabled = opts.enabled;
      if (opts.enabled) {
        this.dailyLossTriggered = false;
      }
    }
    this.configVersion += 1;
    this.logger.info("Capital.com Demo Auto-Trade state updated", {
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
        error: "Capital.com demo credentials are not configured.",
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
      await this.capitalFetch("/api/v1/markets?epics=GOLD");
    } catch {
      return {
        ok: false,
        status: 503,
        error: "Cannot turn on auto-trade while Capital.com pricing is unreachable.",
        enabled: this.enabled,
        risk_pct: this.riskPct,
        config_version: this.configVersion,
      };
    }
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

  public async getAccountSnapshot(): Promise<OandaAccountSummary | null> {
    if (!this.isPracticeConfigured()) return null;
    try {
      const [accRes, posRes] = await Promise.all([
        this.capitalFetch("/api/v1/accounts"),
        this.capitalFetch("/api/v1/positions"),
      ]);
      const accounts: any[] = Array.isArray(accRes?.accounts) ? accRes.accounts : [];
      const acc = accounts.find((a) => a?.preferred) ?? accounts[0];
      if (!acc) return null;

      const balObj = acc.balance ?? {};
      const nav = Number(balObj.balance ?? 0);
      const unrealizedPl = Number(balObj.profitLoss ?? 0);
      const deposit = Number(balObj.deposit ?? nav - unrealizedPl);
      const marginAvailable = Number(balObj.available ?? 0);

      const today = new Date().toISOString().slice(0, 10);
      if (this.dayKey !== today || this.dayStartNav === null) {
        this.dayKey = today;
        this.dayStartNav = nav > 0 ? nav : deposit;
        this.dailyLossTriggered = false;
      }

      const positions: any[] = Array.isArray(posRes?.positions) ? posRes.positions : [];
      const goldPos = positions.find((p) => String(p?.market?.epic ?? "") === "GOLD");
      let openPosition: OandaAccountSummary["openPosition"] = null;
      if (goldPos?.position) {
        const dir = String(goldPos.position.direction ?? "BUY").toUpperCase();
        openPosition = {
          side: dir === "SELL" ? "SHORT" : "LONG",
          units: Math.abs(Number(goldPos.position.size ?? 0)),
          averagePrice: Number(goldPos.position.level ?? 0),
          unrealizedPl: Number(goldPos.position.upl ?? 0),
        };
      }

      return {
        accountId: String(acc.accountId ?? "CAPITAL_DEMO"),
        currency: String(acc.currency ?? "USD"),
        balance: Math.round(deposit * 100) / 100,
        nav: Math.round(nav * 100) / 100,
        unrealizedPl: Math.round(unrealizedPl * 100) / 100,
        marginAvailable: Math.round(marginAvailable * 100) / 100,
        openPosition,
      };
    } catch (err) {
      this.logger.warn("Failed to fetch Capital.com demo account summary", {
        error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
      });
      return null;
    }
  }

  public async listRecentExecutions(limit = 20): Promise<DemoExecutionRow[]> {
    return loadLocalExecutions().slice(0, Math.max(1, Math.min(limit, 50)));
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
      oanda_env: this.cfg.CAPITAL_ENV,
      broker: "capital.com",
      risk_pct: this.riskPct,
      max_daily_loss_pct: this.maxDailyLossPct,
      daily_loss_triggered: this.dailyLossTriggered,
      account,
      recent_executions: recent,
    };
  }

  public async getUsdPerAccountCurrency(currency: string): Promise<number | null> {
    const ccy = (currency || "USD").toUpperCase().trim();
    if (ccy === "USD") return 1.0;

    const directPairs = new Set(["GBP", "EUR", "AUD", "NZD"]);
    const epic = directPairs.has(ccy) ? `${ccy}USD` : `USD${ccy}`;
    try {
      const data = await this.capitalFetch(`/api/v1/markets?epics=${encodeURIComponent(epic)}`);
      const item = Array.isArray(data?.marketDetails) ? data.marketDetails[0] : null;
      const bid = Number(item?.snapshot?.bid ?? 0);
      const ask = Number(item?.snapshot?.offer ?? 0);
      if (!(bid > 0 && ask > 0)) return null;
      const mid = (bid + ask) / 2;
      return directPairs.has(ccy) ? mid : 1.0 / mid;
    } catch (err) {
      this.logger.warn("Failed to fetch FX conversion rate from Capital.com", {
        epic,
        error: err instanceof Error ? this.logger.redact(err.message) : "unknown",
      });
      return null;
    }
  }

  public async enforceTimeStopIfExpired(now: Date = new Date()): Promise<{ closedCount: number; closedIds: string[] }> {
    if (!this.isPracticeConfigured()) return { closedCount: 0, closedIds: [] };
    try {
      const data = await this.capitalFetch("/api/v1/positions");
      const positions: any[] = Array.isArray(data?.positions) ? data.positions : [];
      const metaMap = loadTradeMeta();
      const closedIds: string[] = [];
      for (const item of positions) {
        const epic = String(item?.market?.epic ?? "");
        const inst = EPIC_TO_INST[epic];
        const dealId = String(item?.position?.dealId ?? "");
        const created = item?.position?.createdDateUTC;
        if (!inst || !dealId || !created) continue;
        const openedMs = parseCapitalUtcMs(created);
        if (!Number.isFinite(openedMs)) continue;
        const maxMin = metaMap[dealId]?.maxHoldMinutes ?? this.maxHoldMinutes;
        const ageMin = (now.getTime() - openedMs) / 60_000;
        if (ageMin >= maxMin) {
          await this.capitalFetch(`/api/v1/positions/${encodeURIComponent(dealId)}`, {
            method: "DELETE",
          });
          closedIds.push(dealId);
          this.logger.info("Closed expired Capital.com demo position (time-stop reached)", {
            instrument: inst,
            dealId,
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
   * Moves Stop-Loss to Breakeven once a position reaches +triggerR (+0.70R / +1.0R).
   * Restart-safe: checks broker stopLevel vs entry level before updating.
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
      const data = await this.capitalFetch("/api/v1/positions");
      const positions: any[] = Array.isArray(data?.positions) ? data.positions : [];
      const activeRulePositions = positions.filter((p) => {
        const epic = String(p?.market?.epic ?? "");
        return Boolean(EPIC_TO_INST[epic] && p?.position?.dealId);
      });
      if (activeRulePositions.length === 0) return { managedCount: 0, managedIds: [] };

      const metaMap = loadTradeMeta();
      const managedIds: string[] = [];

      const liveQuotes: Record<string, { bid: number; ask: number }> = {};
      if (typeof liveBid === "number" && liveBid > 0 && typeof liveAsk === "number" && liveAsk > 0) {
        liveQuotes["XAU_USD"] = { bid: liveBid, ask: liveAsk };
      }
      const pRes = await this.getLivePrices();
      if (pRes.ok) {
        for (const [k, v] of Object.entries(pRes.prices)) {
          if (v && v.bid > 0 && v.ask > 0) {
            liveQuotes[k] = { bid: v.bid, ask: v.ask };
          }
        }
      }

      for (const item of activeRulePositions) {
        const epic = String(item.market.epic);
        const inst = EPIC_TO_INST[epic];
        if (!inst) continue;
        const pos = item.position;
        const dealId = String(pos.dealId);
        if (this.partialBeTakenTradeIds.has(dealId)) continue;

        const q = liveQuotes[inst];
        if (!q || !(q.bid > 0 && q.ask > 0)) continue;

        const size = Math.abs(Number(pos.size ?? 0));
        const entryPrice = Number(pos.level ?? 0);
        const currentSl = Number(pos.stopLevel ?? 0);
        const currentTp = pos.limitLevel ? Number(pos.limitLevel) : undefined;
        if (!(size > 0 && entryPrice > 0 && currentSl > 0)) continue;

        const side: "LONG" | "SHORT" = String(pos.direction ?? "BUY").toUpperCase() === "SELL" ? "SHORT" : "LONG";
        const triggerR = metaMap[dealId]?.partialTpR ?? (inst === "EUR_USD" ? 1.0 : 0.70);
        const decimals = instrumentDecimals(inst);

        const evalRes = evaluatePartialTpAndBreakeven({
          side,
          entryPrice,
          currentStopLoss: currentSl,
          currentAbsUnits: Math.max(1, size),
          liveBid: q.bid,
          liveAsk: q.ask,
          triggerR,
          instrument: inst,
        });
        if (!evalRes.shouldTrigger || evalRes.newStopLossPrice === null) continue;

        const updateBody: Record<string, number> = {
          stopLevel: Number(evalRes.newStopLossPrice.toFixed(decimals)),
        };
        if (currentTp && Number.isFinite(currentTp)) {
          updateBody.profitLevel = Number(currentTp.toFixed(decimals));
        }

        await this.capitalFetch(`/api/v1/positions/${encodeURIComponent(dealId)}`, {
          method: "PUT",
          body: JSON.stringify(updateBody),
        });

        this.partialBeTakenTradeIds.add(dealId);
        managedIds.push(dealId);
        this.logger.info("Moved Capital.com Stop-Loss to Breakeven at +R trigger", {
          instrument: inst,
          dealId,
          side,
          triggerR,
          newStopLoss: evalRes.newStopLossPrice,
          currentR: evalRes.currentR,
        });
      }
      return { managedCount: managedIds.length, managedIds };
    } catch (err) {
      this.logger.warn("Breakeven check failed", {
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
    this.pauseAutoTrade();

    if (!this.isPracticeConfigured()) {
      return {
        closed: false,
        paused_auto_trade: true,
        closed_trade_ids: [],
        cancelled_order_ids: [],
        failed: [],
        message: "Auto-trade paused. Capital.com credentials are not configured.",
      };
    }

    const [openRes, pendRes] = await Promise.all([
      this.capitalFetch("/api/v1/positions"),
      this.capitalFetch("/api/v1/workingorders"),
    ]);
    const positions: any[] = Array.isArray(openRes?.positions) ? openRes.positions : [];
    const working: any[] = Array.isArray(pendRes?.workingOrders) ? pendRes.workingOrders : [];
    const rulePositions = positions.filter((p) => Boolean(EPIC_TO_INST[String(p?.market?.epic ?? "")]));
    const ruleOrders = working.filter((o) => Boolean(EPIC_TO_INST[String(o?.workingOrderData?.epic ?? "")]));

    const closedTradeIds: string[] = [];
    const cancelledOrderIds: string[] = [];
    const failed: Array<{ id: string; kind: "trade" | "order"; error: string }> = [];

    for (const p of rulePositions) {
      const id = String(p?.position?.dealId ?? "");
      if (!id) continue;
      try {
        await this.capitalFetch(`/api/v1/positions/${encodeURIComponent(id)}`, { method: "DELETE" });
        closedTradeIds.push(id);
      } catch (err) {
        failed.push({ id, kind: "trade", error: err instanceof Error ? err.message : "Close failed" });
      }
    }
    for (const o of ruleOrders) {
      const id = String(o?.workingOrderData?.dealId ?? "");
      if (!id) continue;
      try {
        await this.capitalFetch(`/api/v1/workingorders/${encodeURIComponent(id)}`, { method: "DELETE" });
        cancelledOrderIds.push(id);
      } catch (err) {
        failed.push({ id, kind: "order", error: err instanceof Error ? err.message : "Cancel failed" });
      }
    }

    const msg =
      rulePositions.length === 0 && ruleOrders.length === 0
        ? "Auto-trade paused. No open positions or pending orders were found on your Capital.com account."
        : `Auto-trade paused. Closed ${closedTradeIds.length}/${rulePositions.length} position(s) and cancelled ${cancelledOrderIds.length}/${ruleOrders.length} pending order(s)${
            failed.length > 0 ? ` (${failed.length} failed — check Capital.com directly)` : ""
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
        this.capitalFetch("/api/v1/positions").then(
          (value) => ({ status: "fulfilled" as const, value }),
          (reason) => ({ status: "rejected" as const, reason })
        ),
        this.capitalFetch("/api/v1/workingorders").then(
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
        for (const item of Array.isArray(tSet.value?.positions) ? tSet.value.positions : []) {
          const epic = String(item?.market?.epic ?? "");
          const inst = EPIC_TO_INST[epic];
          const pos = item?.position;
          if (!inst || !pos?.dealId) continue;
          const tid = String(pos.dealId);
          openTradesOut.push({
            id: tid,
            instrument: inst,
            side: String(pos.direction ?? "BUY").toUpperCase() === "SELL" ? "SELL" : "BUY",
            units: Math.abs(Number(pos.size ?? 0)),
            entry_price: Number(pos.level ?? 0),
            stop_loss: pos.stopLevel ? Number(pos.stopLevel) : null,
            take_profit: pos.limitLevel ? Number(pos.limitLevel) : null,
            unrealized_pl: Number(pos.upl ?? 0),
            open_time: String(pos.createdDateUTC ?? ""),
            system: metaMap[tid]?.system ?? "RULE_ENGINE",
            partial_tp_r: metaMap[tid]?.partialTpR ?? null,
          });
        }
        for (const item of Array.isArray(oSet.value?.workingOrders) ? oSet.value.workingOrders : []) {
          const ord = item?.workingOrderData;
          const inst = EPIC_TO_INST[String(ord?.epic ?? "")];
          if (!inst || !ord?.dealId) continue;
          pendingOut.push({
            id: String(ord.dealId),
            instrument: inst,
            side: String(ord.direction ?? "BUY").toUpperCase() === "SELL" ? "SELL" : "BUY",
            units: Math.abs(Number(ord.orderSize ?? 0)),
            price: Number(ord.orderLevel ?? 0),
            gtd_time: ord.goodTillDateUTC ? String(ord.goodTillDateUTC) : null,
          });
        }
      }
    }

    let moneyAtRiskCcy: number | null = null;
    let moneyAtRiskPct: number | null = null;
    if (accountOk && positionsOk && snap && openTradesOut) {
      let totalRiskUsd = 0;
      const ujMid = ujPx ? (ujPx.bid + ujPx.ask) / 2 : 155;
      for (const tr of openTradesOut) {
        if (tr.stop_loss === null) continue;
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
      is_demo: this.cfg.CAPITAL_ENV === "demo",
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
      return { executed: false, status: "NOT_CONFIGURED", reason: "Capital.com demo credentials not configured." };
    }
    if (!pred || (pred.decision !== "BUY" && pred.decision !== "SELL") || !pred.trade_setup) {
      return { executed: false, status: "NO_SIGNAL", reason: "Latest prediction is NO_TRADE." };
    }
    const predId = String(pred.id || `sig-${Date.now()}`);
    const setup = pred.trade_setup;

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
      const reason = "Unable to read Capital.com Demo account NAV.";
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
      } catch {
        // Non-fatal
      }
    }

    const instrument: RuleInstrument = normalizeRuleInstrument(pred.instrument);
    const epic = INST_TO_EPIC[instrument];
    const isEur = instrument === "EUR_USD";
    const isJpy = instrument === "GBP_JPY" || instrument === "USD_JPY";
    const isNas = instrument === "NAS100_USD";
    const symbolDisplay = displaySymbol(instrument);
    const decimals = instrumentDecimals(instrument);
    const orderType: "MARKET" | "LIMIT" =
      pred.order_type === "LIMIT" && Number(pred.limit_price) > 0 ? "LIMIT" : "MARKET";

    let openPairCount = 0;
    try {
      const [openRes, pendRes] = await Promise.all([
        this.capitalFetch("/api/v1/positions"),
        this.capitalFetch("/api/v1/workingorders"),
      ]);
      const openPositions: any[] = Array.isArray(openRes?.positions) ? openRes.positions : [];
      const workingOrders: any[] = Array.isArray(pendRes?.workingOrders) ? pendRes.workingOrders : [];
      const openPairTrades = openPositions.filter((p) => String(p?.market?.epic ?? "") === epic).length;
      const pendingPairLimits = workingOrders.filter((o) => String(o?.workingOrderData?.epic ?? "") === epic).length;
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

    const slDistRaw = Math.abs(setup.entry_price - setup.stop_loss);
    let slDistUsd = slDistRaw;
    let estCostUsd = isEur ? 0.00014 : isNas ? 2.0 : (this.cfg.ASSUMED_SPREAD_USD || 0.35) + 0.15;
    if (isJpy) {
      let usdJpy = 0;
      try {
        const jpyRes = await this.capitalFetch("/api/v1/markets?epics=USDJPY");
        const p0 = Array.isArray(jpyRes?.marketDetails) ? jpyRes.marketDetails[0] : null;
        const b = Number(p0?.snapshot?.bid ?? 0);
        const a = Number(p0?.snapshot?.offer ?? 0);
        if (b > 0 && a > 0) usdJpy = (b + a) / 2;
      } catch {
        // handled below
      }
      if (!(usdJpy > 50 && usdJpy < 300)) {
        const reason = `Missing valid USDJPY conversion rate for ${instrument} sizing — skipping safely.`;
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
    const sizing = calculateCapitalDealSize({
      instrument,
      accountNav: snap.nav,
      accountCurrency: snap.currency,
      usdPerAccountCurrency: usdPerAccountCcy,
      riskPct: effectiveRiskPct,
      slDistanceUsd: slDistUsd,
      estimatedCostUsd: estCostUsd,
    });
    if (!sizing.ok || sizing.size <= 0) {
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

    const maxUnitsCap = isEur || isJpy ? this.maxPositionUnitsEur : isNas ? this.maxPositionUnitsNas : this.maxPositionUnitsGold;
    const scaledCap = Math.max(0.1, Math.round(maxUnitsCap * riskMult));
    const absUnits = Math.min(sizing.size, scaledCap);
    const signedUnits = pred.decision === "BUY" ? absUnits : -absUnits;

    // Final synchronous gate right before order submission
    if (!this.enabled || this.configVersion !== startVersion) {
      const reason = "Aborted before order submission: auto-trade was paused or settings changed mid-flight.";
      this.logger.warn(reason, { predId, instrument });
      return { executed: false, status: "SKIPPED", reason };
    }

    try {
      let res: any;
      if (orderType === "MARKET") {
        res = await this.capitalFetch("/api/v1/positions", {
          method: "POST",
          body: JSON.stringify({
            epic,
            direction: pred.decision,
            size: absUnits,
            stopLevel: Number(setup.stop_loss.toFixed(decimals)),
            profitLevel: Number(setup.take_profit_1.toFixed(decimals)),
          }),
        });
      } else {
        const gtdHours = Math.max(1, Number(pred.gtd_hours ?? 4));
        const gtdDate = new Date(Date.now() + gtdHours * 3600_000);
        res = await this.capitalFetch("/api/v1/workingorders", {
          method: "POST",
          body: JSON.stringify({
            epic,
            direction: pred.decision,
            size: absUnits,
            level: Number(Number(pred.limit_price ?? setup.entry_price).toFixed(decimals)),
            type: "LIMIT",
            stopLevel: Number(setup.stop_loss.toFixed(decimals)),
            profitLevel: Number(setup.take_profit_1.toFixed(decimals)),
            goodTillDate: formatCapitalGtd(gtdDate),
          }),
        });
      }

      const dealRef = String(res?.dealReference ?? "");
      let dealId = dealRef;
      let execPx = Number(pred.limit_price ?? setup.entry_price);
      let accepted = Boolean(dealRef);
      let rejectReason = "Order was not accepted by Capital.com.";

      if (dealRef) {
        try {
          const confirm = await this.capitalFetch(`/api/v1/confirms/${encodeURIComponent(dealRef)}`);
          const statusStr = String(confirm?.dealStatus ?? "").toUpperCase();
          if (statusStr === "REJECTED") {
            accepted = false;
            rejectReason = String(confirm?.reason ?? "Capital.com rejected order.");
          } else {
            dealId = String(confirm?.affectedDeals?.[0]?.dealId ?? confirm?.dealId ?? dealRef);
            if (Number(confirm?.level) > 0) execPx = Number(confirm.level);
          }
        } catch {
          // If confirm lookup times out, keep dealReference as accepted
        }
      }

      if (accepted) {
        const sysLabel = pred.system || "27SYS_RULE";
        const partialR = Number(pred.partial_tp_r ?? 0.70);
        const maxHoldH = Number(pred.max_hold_hours ?? (isEur || isJpy || isNas ? 72 : 24));
        if (dealId) {
          const metaMap = loadTradeMeta();
          metaMap[dealId] = {
            system: sysLabel,
            instrument,
            partialTpR: partialR,
            maxHoldMinutes: Math.round(maxHoldH * 60),
            openedAt: new Date().toISOString(),
          };
          saveTradeMeta(metaMap);
        }

        const actionTag = orderType === "MARKET" ? "FILLED" : `LIMIT PLACED (${pred.gtd_hours ?? 4}h GTD)`;
        const reason = `[${sysLabel}] ${actionTag} ${pred.decision} ${epic} (${absUnits}) @ ${execPx.toFixed(decimals)} (SL ${setup.stop_loss.toFixed(decimals)} / TP ${setup.take_profit_1.toFixed(decimals)} | BE @ +${partialR}R | ${effectiveRiskPct.toFixed(1)}% risk).`;

        await this.recordExecution({
          prediction_id: predId,
          symbol: symbolDisplay,
          direction: pred.decision,
          units: signedUnits,
          entry_price: execPx,
          stop_loss: setup.stop_loss,
          take_profit: setup.take_profit_1,
          account_nav_before: snap.nav,
          oanda_order_id: dealRef,
          oanda_trade_id: dealId,
          status: "FILLED",
          reason,
        });

        try {
          const alertCfg = loadAlertsConfig();
          if (alertCfg.enabled) {
            const title = `TRADE ${actionTag}: ${pred.decision} ${epic} (${sysLabel})`;
            const body = [
              `System: ${sysLabel}`,
              `Pair: ${epic} (${pred.decision} - ${orderType})`,
              `Entry: ${execPx.toFixed(decimals)} | Size: ${absUnits} (${effectiveRiskPct.toFixed(1)}% risk)`,
              `SL: ${setup.stop_loss.toFixed(decimals)} | TP: ${setup.take_profit_1.toFixed(decimals)}`,
              pred.reason ? `Rule: ${pred.reason}` : "",
            ]
              .filter(Boolean)
              .join("\n");
            await deliverPhoneNotification(alertCfg, title, body, "high");
          }
        } catch {
          // Non-fatal
        }

        return { executed: true, status: "FILLED", reason, order_id: dealRef };
      }

      await this.recordExecution({
        prediction_id: predId,
        symbol: symbolDisplay,
        direction: pred.decision,
        units: signedUnits,
        entry_price: setup.entry_price,
        stop_loss: setup.stop_loss,
        take_profit: setup.take_profit_1,
        account_nav_before: snap.nav,
        status: "REJECTED",
        reason: rejectReason,
      });
      return { executed: false, status: "REJECTED", reason: rejectReason };
    } catch (err) {
      const reason = err instanceof Error ? this.logger.redact(err.message) : "Capital.com order failed";
      await this.recordExecution({
        prediction_id: predId,
        symbol: symbolDisplay,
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
    if (!this.isPracticeConfigured()) {
      return { executed: false, status: "NOT_CONFIGURED", reason: "Capital.com demo credentials not configured." };
    }
    this.inFlight = true;
    try {
      try {
        const pxRes = await this.capitalFetch(`/api/v1/markets?epics=${ALL_EPICS_QUERY}`);
        if (!Array.isArray(pxRes?.marketDetails) || pxRes.marketDetails.length === 0) {
          return { executed: false, status: "STALE", reason: "Skipped scan: Capital.com pricing returned empty." };
        }
      } catch {
        return { executed: false, status: "STALE", reason: "Skipped scan: Capital.com pricing is unreachable." };
      }

      await this.enforceTimeStopIfExpired();

      const { stdout } = await execFileAsync(PYTHON_BIN, [EVALUATOR_SCRIPT], {
        cwd: NEXT_CANDLE_DIR,
        env: this.pythonCapitalEnv(),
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
        reason: err instanceof Error ? this.logger.redact(err.message) : "Failed to run Rule Evaluator.",
      };
    } finally {
      this.inFlight = false;
    }
  }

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
    if (p.XAU_USD && p.EUR_USD && p.GBP_JPY && p.USD_JPY && p.NAS100_USD) {
      this.livePricesCache.ts = Date.now();
    }
  }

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
          const pRes = await this.capitalFetch(`/api/v1/markets?epics=${ALL_EPICS_QUERY}`);
          const details: any[] = Array.isArray(pRes?.marketDetails) ? pRes.marketDetails : [];
          if (details.length === 0) return false;
          const next: NonNullable<CapitalDemoTrader["livePricesCache"]>["prices"] = { ...empty };
          for (const item of details) {
            const epic = String(item?.instrument?.epic ?? "");
            const inst = EPIC_TO_INST[epic];
            const snap = item?.snapshot ?? {};
            const bid = Number(snap.bid ?? 0);
            const ask = Number(snap.offer ?? 0);
            if (!inst || !(bid > 0 && ask > 0)) continue;
            const tradeable = String(snap.marketStatus ?? "").toUpperCase() === "TRADEABLE";
            const parsedTime = parseCapitalUtcMs(snap.updateTimeUTC ?? snap.updateTime);
            const tickAgeMs = Number.isFinite(parsedTime) ? Math.max(0, serverNowMs - parsedTime) : null;
            if (inst === "XAU_USD") {
              next.XAU_USD = { bid, ask, spread: Math.round((ask - bid) * 100) / 100, tradeable, tick_age_ms: tickAgeMs };
            } else if (inst === "EUR_USD") {
              next.EUR_USD = { bid, ask, spreadPips: Math.round((ask - bid) * 100_000) / 10, tradeable, tick_age_ms: tickAgeMs };
            } else if (inst === "GBP_JPY") {
              next.GBP_JPY = { bid, ask, spreadPips: Math.round((ask - bid) * 1_000) / 10, tradeable, tick_age_ms: tickAgeMs };
            } else if (inst === "USD_JPY") {
              next.USD_JPY = { bid, ask, spreadPips: Math.round((ask - bid) * 1_000) / 10, tradeable, tick_age_ms: tickAgeMs };
            } else if (inst === "NAS100_USD") {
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
    if (this.livePricesCache && Date.now() - this.livePricesCache.ts < 10_000) {
      return { ok: true, prices: this.livePricesCache.prices };
    }
    return { ok: false, prices: empty };
  }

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
      GOLD: "XAU_USD",
      EURUSD: "EUR_USD",
      EUR_USD: "EUR_USD",
      GBPJPY: "GBP_JPY",
      GBP_JPY: "GBP_JPY",
      USDJPY: "USD_JPY",
      USD_JPY: "USD_JPY",
      NAS100: "NAS100_USD",
      NAS100_USD: "NAS100_USD",
      US100: "NAS100_USD",
    };
    const inst = mapInst[rawInstrument.toUpperCase().replace("/", "_")] ?? "XAU_USD";
    const epic = INST_TO_EPIC[inst];
    const mapRes: Record<string, string> = {
      "5m": "MINUTE_5",
      "15m": "MINUTE_15",
      "30m": "MINUTE_30",
      "1h": "HOUR",
      "4h": "HOUR_4",
      D: "DAY",
      W: "WEEK",
    };
    const res = mapRes[rawTf] ?? "HOUR";
    if (!this.isPracticeConfigured()) {
      return { ok: false, instrument: inst, tf: rawTf, candles: [], error: "Capital.com not configured." };
    }
    try {
      const json = await this.capitalFetch(`/api/v1/prices/${encodeURIComponent(epic)}?resolution=${res}&max=1000`);
      const candles = (Array.isArray(json?.prices) ? json.prices : [])
        .map((item: any) => {
          const t = parseCapitalUtcMs(item?.snapshotTimeUTC ?? item?.snapshotTime);
          const ob = Number(item?.openPrice?.bid);
          const oa = Number(item?.openPrice?.ask);
          const hb = Number(item?.highPrice?.bid);
          const ha = Number(item?.highPrice?.ask);
          const lb = Number(item?.lowPrice?.bid);
          const la = Number(item?.lowPrice?.ask);
          const cb = Number(item?.closePrice?.bid);
          const ca = Number(item?.closePrice?.ask);
          if (![t, ob, oa, hb, ha, lb, la, cb, ca].every(Number.isFinite)) return null;
          return {
            t,
            o: (ob + oa) / 2,
            h: (hb + ha) / 2,
            l: (lb + la) / 2,
            c: (cb + ca) / 2,
          };
        })
        .filter((k: any) => k !== null);
      return { ok: true, instrument: inst, tf: rawTf, candles };
    } catch (err) {
      return {
        ok: false,
        instrument: inst,
        tf: rawTf,
        candles: [],
        error: err instanceof Error ? this.logger.redact(err.message) : "Failed to fetch Capital.com candles.",
      };
    }
  }

  public async getChartRuleHighlights(rawInstrument: string): Promise<any> {
    const mapInst: Record<string, string> = {
      XAUUSD: "XAU_USD",
      XAU_USD: "XAU_USD",
      GOLD: "XAU_USD",
      EURUSD: "EUR_USD",
      EUR_USD: "EUR_USD",
      GBPJPY: "GBP_JPY",
      GBP_JPY: "GBP_JPY",
      USDJPY: "USD_JPY",
      USD_JPY: "USD_JPY",
      NAS100: "NAS100_USD",
      NAS100_USD: "NAS100_USD",
      US100: "NAS100_USD",
    };
    const inst = mapInst[rawInstrument.toUpperCase().replace("/", "_")] ?? "XAU_USD";
    const now = Date.now();
    const cached = this.chartRulesCache.get(inst);
    if (cached && now - cached.ts < 60_000) {
      return cached.data;
    }
    if (!this.isPracticeConfigured()) {
      return { ok: false, symbol: inst, markers: [], zones: [], error: "Capital.com not configured." };
    }
    const scriptPath = path.resolve(NEXT_CANDLE_DIR, "src", "zones", "chart_rule_scanner.py");
    try {
      const { stdout } = await execFileAsync(PYTHON_BIN, [scriptPath, "--symbol", inst, "--bars", "890"], {
        cwd: NEXT_CANDLE_DIR,
        env: this.pythonCapitalEnv(),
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

  public async getGoldMlOutlook(forceRefresh = false): Promise<any> {
    const now = Date.now();
    if (!forceRefresh && this.mlOutlookCache && now - this.mlOutlookCache.ts < 90_000) {
      return this.mlOutlookCache.data;
    }
    if (!this.isPracticeConfigured()) {
      return { ok: false, error: "Capital.com Demo credentials not configured." };
    }
    try {
      const { stdout } = await execFileAsync(PYTHON_BIN, [GOLD_ML_OUTLOOK_SCRIPT], {
        cwd: NEXT_CANDLE_DIR,
        env: this.pythonCapitalEnv(),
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
