import { SYMBOL } from "../../shared/constants.ts";
import type { Candle, StoredTimeframe } from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import type { CreditBudgetManager } from "./budget.ts";
import { nyLocalToUtc } from "./calendar.ts";
import {
  ProviderRequestError,
  type CreditPriority,
  type FetchCandlesOptions,
  type LiveQuote,
  type MarketDataProvider,
  type NormalizedCandleResult,
} from "./provider.ts";

const TWELVE_DATA_BASE = "https://api.twelvedata.com";
const REQUEST_TIMEOUT_MS = 10_000;
const FIFTEEN_MIN_MS = 15 * 60 * 1000;
const ONE_DAY_MIN_MS = 23 * 60 * 60 * 1000;

export interface TwelveDataSeriesItem {
  datetime: string;
  open: string;
  high: string;
  low: string;
  close: string;
}

export interface TwelveDataSeriesResponse {
  status?: string;
  code?: number;
  message?: string;
  meta?: {
    symbol?: string;
    interval?: string;
    exchange_timezone?: string;
  };
  values?: TwelveDataSeriesItem[];
}

export interface TwelveDataPriceResponse {
  status?: string;
  code?: number;
  message?: string;
  price?: string;
  timestamp?: number;
}

function assertTwelveDataOk(
  payload: { status?: string; code?: number; message?: string },
  redact: (s: string) => string
): void {
  if (payload.status === "error") {
    const code = Number(payload.code ?? 500);
    const msg = redact(payload.message ?? "Twelve Data returned an error.");
    const isRateLimit = code === 429 || /credit|limit|rate/i.test(msg);
    throw new ProviderRequestError({
      provider: "twelvedata",
      code: isRateLimit ? "RATE_LIMITED" : "PROVIDER_ERROR",
      message: `Twelve Data error (${code}): ${msg}`,
      retryable: isRateLimit || code >= 500,
      httpStatus: code,
    });
  }
}

/**
 * Parses Twelve Data datetime strings (UTC when timezone=UTC is requested).
 * For `1d` bars supplied as YYYY-MM-DD, maps to the corresponding 17:00 America/New_York
 * session open (previous calendar day 17:00 NY) stored in UTC.
 */
function parseTwelveDataTimestamp(
  rawDatetime: string,
  timeframe: StoredTimeframe
): Date | null {
  const trimmed = rawDatetime.trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(trimmed) && timeframe === "1d") {
    const [yStr, mStr, dStr] = trimmed.split("-");
    const y = Number(yStr);
    const m = Number(mStr);
    const d = Number(dStr);
    const prevDay = new Date(Date.UTC(y, m - 1, d - 1));
    return nyLocalToUtc(
      prevDay.getUTCFullYear(),
      prevDay.getUTCMonth() + 1,
      prevDay.getUTCDate(),
      17,
      0,
      0
    );
  }

  const normalized = trimmed.includes("T")
    ? trimmed
    : trimmed.replace(" ", "T");
  const withZ = normalized.endsWith("Z") ? normalized : `${normalized}Z`;
  const parsed = new Date(withZ);
  return Number.isNaN(parsed.getTime()) ? null : parsed;
}

/**
 * Normalizes a Twelve Data `/time_series` response into canonical XAU/USD candles.
 * Always validates JSON `status === "error"` even on HTTP 200.
 * Pure & deterministic — exported for direct unit testing.
 */
export function normalizeTwelveDataSeriesResponse(
  payload: TwelveDataSeriesResponse,
  timeframe: StoredTimeframe,
  now: Date = new Date(),
  redact: (s: string) => string = (s) => s
): NormalizedCandleResult {
  assertTwelveDataOk(payload, redact);

  const values = Array.isArray(payload.values) ? payload.values : [];
  const completed: Candle[] = [];
  let forming: Candle | null = null;
  let latestTimestamp = now.toISOString();

  const durationMs = timeframe === "15min" ? FIFTEEN_MIN_MS : ONE_DAY_MIN_MS;

  for (const row of values) {
    const parsedTime = parseTwelveDataTimestamp(row.datetime, timeframe);
    if (!parsedTime) continue;

    const open = Number(row.open);
    const high = Number(row.high);
    const low = Number(row.low);
    const close = Number(row.close);
    const isComplete = parsedTime.getTime() + durationMs <= now.getTime();
    const isoTs = parsedTime.toISOString();

    const candle: Candle = {
      symbol: SYMBOL,
      timeframe,
      timestamp: isoTs,
      open,
      high,
      low,
      close,
      spread_close: null,
      volume: null,
      volume_type: "none",
      data_source: "twelvedata",
      is_complete: isComplete,
    };

    if (isoTs > latestTimestamp || completed.length === 0) {
      latestTimestamp = isoTs;
    }

    if (isComplete) {
      completed.push(candle);
    } else if (!forming || candle.timestamp > forming.timestamp) {
      forming = candle;
    }
  }

  completed.sort((a, b) => a.timestamp.localeCompare(b.timestamp));

  return {
    provider: "twelvedata",
    timeframe,
    completed,
    forming,
    creditsUsed: 1,
    providerTimestamp: latestTimestamp,
  };
}

/**
 * Normalizes a Twelve Data `/price` response.
 * Because Twelve Data does not supply bid/ask, bid & ask are null and spread uses
 * ASSUMED_SPREAD_USD with `spread_is_assumed = true` and `bid_ask_available = false`.
 */
export function normalizeTwelveDataPriceResponse(
  payload: TwelveDataPriceResponse,
  assumedSpreadUsd: number,
  fetchedAt: Date = new Date(),
  redact: (s: string) => string = (s) => s
): LiveQuote {
  assertTwelveDataOk(payload, redact);

  const price = Number(payload.price);
  if (!Number.isFinite(price) || price <= 0) {
    throw new ProviderRequestError({
      provider: "twelvedata",
      code: "PROVIDER_ERROR",
      message: "Twelve Data /price returned an invalid price value.",
      retryable: true,
    });
  }

  const providerTs =
    typeof payload.timestamp === "number" && Number.isFinite(payload.timestamp)
      ? new Date(payload.timestamp * 1000).toISOString()
      : fetchedAt.toISOString();

  return {
    symbol: SYMBOL,
    price: Math.round(price * 100_000) / 100_000,
    bid: null,
    ask: null,
    spread: assumedSpreadUsd,
    bid_ask_available: false,
    spread_is_assumed: true,
    provider: "twelvedata",
    provider_timestamp: providerTs,
    fetched_at: fetchedAt.toISOString(),
    creditsUsed: 1,
  };
}

function formatTwelveDataDateParam(d: Date): string {
  return d.toISOString().replace("T", " ").slice(0, 19);
}

export class TwelveDataProvider implements MarketDataProvider {
  readonly name = "twelvedata" as const;

  constructor(
    private readonly config: AppConfig,
    private readonly budget: CreditBudgetManager,
    private readonly logger: Logger,
    private readonly fetchImpl: typeof fetch = fetch
  ) {}

  isConfigured(): boolean {
    return Boolean(this.config.TWELVE_DATA_API_KEY);
  }

  private async requestJson<T extends { status?: string; code?: number; message?: string }>(
    url: URL,
    priority: CreditPriority
  ): Promise<T> {
    if (!this.isConfigured()) {
      throw new ProviderRequestError({
        provider: "twelvedata",
        code: "NOT_CONFIGURED",
        message: "TWELVE_DATA_API_KEY is not configured.",
        retryable: false,
      });
    }

    const budgetCheck = await this.budget.canSpend("twelvedata", 1, priority);
    if (!budgetCheck.allowed) {
      throw new ProviderRequestError({
        provider: "twelvedata",
        code: "RATE_LIMITED",
        message: budgetCheck.reason ?? "Twelve Data credit budget exceeded.",
        retryable: true,
        httpStatus: 429,
      });
    }

    url.searchParams.set("apikey", this.config.TWELVE_DATA_API_KEY ?? "");

    let res: globalThis.Response;
    try {
      res = await this.fetchImpl(url.toString(), {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
    } catch (err) {
      const msg =
        err instanceof Error ? this.logger.redact(err.message) : "Network error";
      throw new ProviderRequestError({
        provider: "twelvedata",
        code: "PROVIDER_ERROR",
        message: `Twelve Data request failed: ${msg}`,
        retryable: true,
      });
    }

    await this.budget.recordUsage("twelvedata", 1, 1);

    if (res.status === 429) {
      throw new ProviderRequestError({
        provider: "twelvedata",
        code: "RATE_LIMITED",
        message: "Twelve Data HTTP 429 rate limit exceeded.",
        retryable: true,
        httpStatus: 429,
      });
    }

    if (!res.ok) {
      throw new ProviderRequestError({
        provider: "twelvedata",
        code: "PROVIDER_ERROR",
        message: `Twelve Data HTTP error (${res.status}).`,
        retryable: res.status >= 500,
        httpStatus: res.status,
      });
    }

    const payload = (await res.json()) as T;
    assertTwelveDataOk(payload, this.logger.redact);
    return payload;
  }

  async fetchCandles(
    opts: FetchCandlesOptions
  ): Promise<NormalizedCandleResult> {
    const url = new URL("/time_series", TWELVE_DATA_BASE);
    url.searchParams.set("symbol", SYMBOL);
    url.searchParams.set(
      "interval",
      opts.timeframe === "15min" ? "15min" : "1day"
    );
    url.searchParams.set("timezone", "UTC");
    url.searchParams.set("order", "ASC");
    url.searchParams.set(
      "outputsize",
      String(Math.min(Math.max(1, opts.count ?? 500), 5000))
    );

    if (opts.from) {
      url.searchParams.set("start_date", formatTwelveDataDateParam(opts.from));
    }
    if (opts.to) {
      url.searchParams.set("end_date", formatTwelveDataDateParam(opts.to));
    }

    const payload = await this.requestJson<TwelveDataSeriesResponse>(
      url,
      opts.priority ?? "PRICE_POLL"
    );
    return normalizeTwelveDataSeriesResponse(
      payload,
      opts.timeframe,
      new Date(),
      this.logger.redact
    );
  }

  async fetchLiveQuote(
    priority: CreditPriority = "PRICE_POLL"
  ): Promise<LiveQuote> {
    const url = new URL("/price", TWELVE_DATA_BASE);
    url.searchParams.set("symbol", SYMBOL);

    const payload = await this.requestJson<TwelveDataPriceResponse>(
      url,
      priority
    );
    return normalizeTwelveDataPriceResponse(
      payload,
      this.config.ASSUMED_SPREAD_USD,
      new Date(),
      this.logger.redact
    );
  }
}
