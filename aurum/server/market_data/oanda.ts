import { OANDA_SYMBOL, SYMBOL } from "../../shared/constants.ts";
import type { Candle, StoredTimeframe } from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import type { CreditBudgetManager } from "./budget.ts";
import {
  ProviderRequestError,
  type CreditPriority,
  type FetchCandlesOptions,
  type LiveQuote,
  type MarketDataProvider,
  type NormalizedCandleResult,
} from "./provider.ts";

const OANDA_PRACTICE_BASE = "https://api-fxpractice.oanda.com";
const OANDA_LIVE_BASE = "https://api-fxtrade.oanda.com";
const REQUEST_TIMEOUT_MS = 10_000;
const RETRY_DELAYS_MS = [400, 1000] as const;

export interface OandaOhlc {
  o: string;
  h: string;
  l: string;
  c: string;
}

export interface OandaRawCandle {
  complete: boolean;
  volume: number;
  time: string;
  mid?: OandaOhlc;
  bid?: OandaOhlc;
  ask?: OandaOhlc;
}

export interface OandaCandlesResponse {
  instrument?: string;
  granularity?: string;
  candles?: OandaRawCandle[];
}

export interface OandaPricingItem {
  instrument: string;
  time: string;
  status?: string;
  closeoutBid?: string;
  closeoutAsk?: string;
  bids?: Array<{ price: string; liquidity?: number }>;
  asks?: Array<{ price: string; liquidity?: number }>;
}

export interface OandaPricingResponse {
  time?: string;
  prices?: OandaPricingItem[];
}

function round5(n: number): number {
  return Math.round(n * 100_000) / 100_000;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Normalizes an OANDA v20 `price=MBA` candles response into AURUM canonical XAU/USD candles.
 * Pure & deterministic — exported for direct unit testing against recorded fixtures.
 */
export function normalizeOandaCandlesResponse(
  payload: OandaCandlesResponse,
  timeframe: StoredTimeframe,
  now: Date = new Date()
): NormalizedCandleResult {
  const rawCandles = Array.isArray(payload.candles) ? payload.candles : [];
  const completed: Candle[] = [];
  let forming: Candle | null = null;
  let latestTimestamp = now.toISOString();

  for (const item of rawCandles) {
    if (!item.mid) continue;
    const parsedTime = new Date(item.time);
    if (Number.isNaN(parsedTime.getTime())) continue;
    const isoTs = parsedTime.toISOString();

    const open = Number(item.mid.o);
    const high = Number(item.mid.h);
    const low = Number(item.mid.l);
    const close = Number(item.mid.c);

    let spreadClose: number | null = null;
    if (item.ask?.c !== undefined && item.bid?.c !== undefined) {
      const askClose = Number(item.ask.c);
      const bidClose = Number(item.bid.c);
      if (Number.isFinite(askClose) && Number.isFinite(bidClose)) {
        spreadClose = round5(Math.max(0, askClose - bidClose));
      }
    }

    const volume =
      typeof item.volume === "number" && Number.isFinite(item.volume)
        ? item.volume
        : null;

    const candle: Candle = {
      symbol: SYMBOL,
      timeframe,
      timestamp: isoTs,
      open,
      high,
      low,
      close,
      spread_close: spreadClose,
      volume,
      volume_type: volume !== null ? "tick" : "none",
      data_source: "oanda",
      is_complete: Boolean(item.complete),
    };

    latestTimestamp = isoTs;
    if (candle.is_complete) {
      completed.push(candle);
    } else {
      forming = candle;
    }
  }

  completed.sort((a, b) => a.timestamp.localeCompare(b.timestamp));

  return {
    provider: "oanda",
    timeframe,
    completed,
    forming,
    creditsUsed: 1,
    providerTimestamp: latestTimestamp,
  };
}

/**
 * Normalizes an OANDA v20 `/pricing` response into a canonical AURUM LiveQuote.
 * Pure & deterministic — exported for unit testing.
 */
export function normalizeOandaPricingResponse(
  payload: OandaPricingResponse,
  fetchedAt: Date = new Date()
): LiveQuote {
  const prices = Array.isArray(payload.prices) ? payload.prices : [];
  const match =
    prices.find((p) => p.instrument === OANDA_SYMBOL) ?? prices[0];

  if (!match) {
    throw new ProviderRequestError({
      provider: "oanda",
      code: "PROVIDER_ERROR",
      message: "OANDA pricing response did not contain XAU_USD quote data.",
      retryable: true,
    });
  }

  const rawBid = match.closeoutBid ?? match.bids?.[0]?.price;
  const rawAsk = match.closeoutAsk ?? match.asks?.[0]?.price;
  const bid = Number(rawBid);
  const ask = Number(rawAsk);

  if (!Number.isFinite(bid) || !Number.isFinite(ask) || bid <= 0 || ask <= 0) {
    throw new ProviderRequestError({
      provider: "oanda",
      code: "PROVIDER_ERROR",
      message: "OANDA pricing response returned invalid bid/ask prices.",
      retryable: true,
    });
  }

  const price = round5((bid + ask) / 2);
  const spread = round5(Math.max(0, ask - bid));
  const providerDate = new Date(match.time || payload.time || fetchedAt);
  const providerTimestamp = Number.isNaN(providerDate.getTime())
    ? fetchedAt.toISOString()
    : providerDate.toISOString();

  return {
    symbol: SYMBOL,
    price,
    bid: round5(bid),
    ask: round5(ask),
    spread,
    bid_ask_available: true,
    spread_is_assumed: false,
    provider: "oanda",
    provider_timestamp: providerTimestamp,
    fetched_at: fetchedAt.toISOString(),
    creditsUsed: 1,
  };
}

export class OandaProvider implements MarketDataProvider {
  readonly name = "oanda" as const;
  private readonly baseUrl: string;

  constructor(
    private readonly config: AppConfig,
    private readonly budget: CreditBudgetManager,
    private readonly logger: Logger,
    private readonly fetchImpl: typeof fetch = fetch
  ) {
    this.baseUrl =
      config.OANDA_ENV === "live" ? OANDA_LIVE_BASE : OANDA_PRACTICE_BASE;
  }

  isConfigured(): boolean {
    return Boolean(this.config.OANDA_API_TOKEN && this.config.OANDA_ACCOUNT_ID);
  }

  private async requestJson<T>(url: URL): Promise<T> {
    if (!this.isConfigured()) {
      throw new ProviderRequestError({
        provider: "oanda",
        code: "NOT_CONFIGURED",
        message: "OANDA_API_TOKEN and OANDA_ACCOUNT_ID must be configured.",
        retryable: false,
      });
    }

    let lastError: ProviderRequestError | null = null;

    for (let attempt = 0; attempt <= RETRY_DELAYS_MS.length; attempt++) {
      try {
        const res = await this.fetchImpl(url.toString(), {
          method: "GET",
          headers: {
            Authorization: `Bearer ${this.config.OANDA_API_TOKEN}`,
            Accept: "application/json",
            "Accept-Datetime-Format": "RFC3339",
          },
          signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
        });

        await this.budget.recordUsage("oanda", 1, 1);

        if (res.status === 429) {
          lastError = new ProviderRequestError({
            provider: "oanda",
            code: "RATE_LIMITED",
            message: "OANDA API rate limit exceeded (HTTP 429).",
            retryable: true,
            httpStatus: 429,
          });
        } else if (res.status >= 500) {
          lastError = new ProviderRequestError({
            provider: "oanda",
            code: "PROVIDER_ERROR",
            message: `OANDA upstream server error (HTTP ${res.status}).`,
            retryable: true,
            httpStatus: res.status,
          });
        } else if (!res.ok) {
          let detail = `HTTP ${res.status}`;
          try {
            const errBody = (await res.json()) as { errorMessage?: string };
            if (errBody.errorMessage) {
              detail = `${detail}: ${this.logger.redact(errBody.errorMessage)}`;
            }
          } catch {
            // ignore non-JSON error body
          }
          throw new ProviderRequestError({
            provider: "oanda",
            code: "PROVIDER_ERROR",
            message: `OANDA API request failed (${detail}).`,
            retryable: false,
            httpStatus: res.status,
          });
        } else {
          return (await res.json()) as T;
        }
      } catch (err) {
        if (err instanceof ProviderRequestError) {
          if (!err.retryable) throw err;
          lastError = err;
        } else {
          const msg = err instanceof Error ? this.logger.redact(err.message) : "Network error";
          lastError = new ProviderRequestError({
            provider: "oanda",
            code: "PROVIDER_ERROR",
            message: `OANDA request failed: ${msg}`,
            retryable: true,
          });
        }
      }

      const delay = RETRY_DELAYS_MS[attempt];
      if (delay !== undefined) {
        await sleep(delay);
      }
    }

    throw (
      lastError ??
      new ProviderRequestError({
        provider: "oanda",
        code: "PROVIDER_ERROR",
        message: "OANDA request failed after retries.",
        retryable: true,
      })
    );
  }

  async fetchCandles(
    opts: FetchCandlesOptions
  ): Promise<NormalizedCandleResult> {
    const url = new URL(
      `/v3/instruments/${OANDA_SYMBOL}/candles`,
      this.baseUrl
    );
    url.searchParams.set("price", "MBA");

    if (opts.timeframe === "15min") {
      url.searchParams.set("granularity", "M15");
    } else {
      url.searchParams.set("granularity", "D");
      url.searchParams.set("alignmentTimezone", "America/New_York");
      url.searchParams.set("dailyAlignment", "17");
    }

    // OANDA v20 rule: cannot send `count` together with BOTH `from` and `to`.
    const safeCount = Math.min(Math.max(1, opts.count ?? 500), 5000);
    if (opts.from && opts.to) {
      url.searchParams.set("from", opts.from.toISOString());
      url.searchParams.set("to", opts.to.toISOString());
    } else if (opts.from) {
      url.searchParams.set("from", opts.from.toISOString());
      url.searchParams.set("count", String(safeCount));
    } else if (opts.to) {
      url.searchParams.set("to", opts.to.toISOString());
      url.searchParams.set("count", String(safeCount));
    } else {
      url.searchParams.set("count", String(safeCount));
    }

    const payload = await this.requestJson<OandaCandlesResponse>(url);
    return normalizeOandaCandlesResponse(payload, opts.timeframe);
  }

  async fetchLiveQuote(_priority?: CreditPriority): Promise<LiveQuote> {
    const accountId = encodeURIComponent(this.config.OANDA_ACCOUNT_ID ?? "");
    const url = new URL(`/v3/accounts/${accountId}/pricing`, this.baseUrl);
    url.searchParams.set("instruments", OANDA_SYMBOL);

    const payload = await this.requestJson<OandaPricingResponse>(url);
    return normalizeOandaPricingResponse(payload, new Date());
  }
}
