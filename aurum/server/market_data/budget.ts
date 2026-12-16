import type { Pool } from "pg";
import type {
  CreditUsageStatus,
  MarketProvider,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { CreditPriority } from "./provider.ts";

interface PlanQuota {
  perMinute: number;
  perDay: number;
}

const TWELVE_DATA_PLAN_QUOTAS: Record<AppConfig["TWELVE_DATA_PLAN"], PlanQuota> = {
  free: { perMinute: 8, perDay: 800 },
  grow: { perMinute: 55, perDay: 50_000 },
  pro: { perMinute: 377, perDay: 500_000 },
};

const PRIORITY_RANK: Record<CreditPriority, number> = {
  CANDLE_CLOSE: 3,
  PRICE_POLL: 2,
  BACKFILL: 1,
};

export interface BudgetCheckDecision {
  allowed: boolean;
  reason?: string;
}

/**
 * Tracks per-minute and daily API credit budgets (primarily enforcing Twelve Data
 * quotas while also recording OANDA request counts in provider_usage).
 * Priority order: CANDLE_CLOSE > PRICE_POLL > BACKFILL.
 * BACKFILL is permitted only when >30% of the daily Twelve Data budget remains.
 */
export class CreditBudgetManager {
  private readonly perMinLimit: number;
  private readonly perDayLimit: number;
  private readonly minuteWindow: Array<{ ts: number; credits: number }> = [];
  private memoryDayKey = "";
  private memoryCreditsToday: Record<MarketProvider, number> = {
    oanda: 0,
    twelvedata: 0,
  };
  private memoryRequestsToday: Record<MarketProvider, number> = {
    oanda: 0,
    twelvedata: 0,
  };

  constructor(
    config: AppConfig,
    private readonly pool: Pool | null
  ) {
    const defaults = TWELVE_DATA_PLAN_QUOTAS[config.TWELVE_DATA_PLAN];
    this.perMinLimit = config.TWELVE_DATA_CREDITS_PER_MIN ?? defaults.perMinute;
    this.perDayLimit = config.TWELVE_DATA_CREDITS_PER_DAY ?? defaults.perDay;
  }

  private utcDayKey(now: Date): string {
    return now.toISOString().slice(0, 10);
  }

  private resetIfNewDay(now: Date): void {
    const key = this.utcDayKey(now);
    if (this.memoryDayKey !== key) {
      this.memoryDayKey = key;
      this.memoryCreditsToday = { oanda: 0, twelvedata: 0 };
      this.memoryRequestsToday = { oanda: 0, twelvedata: 0 };
    }
  }

  private pruneMinuteWindow(nowMs: number): number {
    const cutoff = nowMs - 60_000;
    while (
      this.minuteWindow.length > 0 &&
      (this.minuteWindow[0]?.ts ?? 0) <= cutoff
    ) {
      this.minuteWindow.shift();
    }
    return this.minuteWindow.reduce((sum, item) => sum + item.credits, 0);
  }

  async getTodayUsage(
    provider: MarketProvider,
    now: Date = new Date()
  ): Promise<{ credits_used: number; requests: number }> {
    this.resetIfNewDay(now);
    if (!this.pool) {
      return {
        credits_used: this.memoryCreditsToday[provider],
        requests: this.memoryRequestsToday[provider],
      };
    }

    try {
      const res = await this.pool.query<{
        credits_used: number;
        requests: number;
      }>(
        `SELECT credits_used, requests
         FROM provider_usage
         WHERE provider = $1 AND usage_date = CURRENT_DATE`,
        [provider]
      );
      const row = res.rows[0];
      if (!row) {
        return {
          credits_used: this.memoryCreditsToday[provider],
          requests: this.memoryRequestsToday[provider],
        };
      }
      this.memoryCreditsToday[provider] = Math.max(
        this.memoryCreditsToday[provider],
        Number(row.credits_used)
      );
      this.memoryRequestsToday[provider] = Math.max(
        this.memoryRequestsToday[provider],
        Number(row.requests)
      );
      return {
        credits_used: this.memoryCreditsToday[provider],
        requests: this.memoryRequestsToday[provider],
      };
    } catch {
      return {
        credits_used: this.memoryCreditsToday[provider],
        requests: this.memoryRequestsToday[provider],
      };
    }
  }

  async canSpend(
    provider: MarketProvider,
    cost: number,
    priority: CreditPriority,
    now: Date = new Date()
  ): Promise<BudgetCheckDecision> {
    if (provider !== "twelvedata") {
      return { allowed: true };
    }

    this.resetIfNewDay(now);
    const usedLastMinute = this.pruneMinuteWindow(now.getTime());
    const today = await this.getTodayUsage("twelvedata", now);

    // Reserve 1 credit/min headroom for CANDLE_CLOSE over lower priorities
    const effectiveMinLimit =
      PRIORITY_RANK[priority] < PRIORITY_RANK.CANDLE_CLOSE
        ? Math.max(1, this.perMinLimit - 1)
        : this.perMinLimit;

    if (usedLastMinute + cost > effectiveMinLimit) {
      return {
        allowed: false,
        reason: `Twelve Data per-minute credit limit reached (${usedLastMinute}/${this.perMinLimit} used; priority=${priority}).`,
      };
    }

    if (today.credits_used + cost > this.perDayLimit) {
      return {
        allowed: false,
        reason: `Twelve Data daily credit limit exhausted (${today.credits_used}/${this.perDayLimit}).`,
      };
    }

    // Backfill only runs when strictly > 30% of daily budget remains
    if (priority === "BACKFILL") {
      const remainingAfter = this.perDayLimit - (today.credits_used + cost);
      const remainingPct = remainingAfter / this.perDayLimit;
      if (remainingPct <= 0.3) {
        return {
          allowed: false,
          reason: `Twelve Data backfill paused: daily remaining budget (${Math.round(
            remainingPct * 100
          )}%) is at or below 30% reserve threshold.`,
        };
      }
    }

    return { allowed: true };
  }

  async recordUsage(
    provider: MarketProvider,
    credits: number,
    requests = 1,
    now: Date = new Date()
  ): Promise<void> {
    this.resetIfNewDay(now);
    if (provider === "twelvedata" && credits > 0) {
      this.minuteWindow.push({ ts: now.getTime(), credits });
      this.pruneMinuteWindow(now.getTime());
    }

    this.memoryCreditsToday[provider] += credits;
    this.memoryRequestsToday[provider] += requests;

    if (!this.pool) {
      return;
    }

    try {
      await this.pool.query(
        `INSERT INTO provider_usage (provider, usage_date, credits_used, requests, last_request_at)
         VALUES ($1, CURRENT_DATE, $2, $3, now())
         ON CONFLICT (provider, usage_date)
         DO UPDATE SET
           credits_used = provider_usage.credits_used + EXCLUDED.credits_used,
           requests = provider_usage.requests + EXCLUDED.requests,
           last_request_at = now()`,
        [provider, credits, requests]
      );
    } catch {
      // Usage logging failure must not crash market ingestion
    }
  }

  async getStatus(
    provider: MarketProvider,
    now: Date = new Date()
  ): Promise<CreditUsageStatus> {
    const today = await this.getTodayUsage(provider, now);
    if (provider === "twelvedata") {
      const remaining = Math.max(0, this.perDayLimit - today.credits_used);
      return {
        provider,
        credits_used_today: today.credits_used,
        requests_today: today.requests,
        daily_limit: this.perDayLimit,
        per_minute_limit: this.perMinLimit,
        remaining_daily_pct:
          Math.round((remaining / this.perDayLimit) * 1000) / 10,
      };
    }

    return {
      provider,
      credits_used_today: today.credits_used,
      requests_today: today.requests,
      daily_limit: null,
      per_minute_limit: null,
      remaining_daily_pct: null,
    };
  }
}
