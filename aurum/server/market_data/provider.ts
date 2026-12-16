import type {
  AurumSymbol,
  Candle,
  MarketProvider,
  StoredTimeframe,
} from "../../shared/contracts.ts";

export type CreditPriority = "CANDLE_CLOSE" | "PRICE_POLL" | "BACKFILL";

export interface FetchCandlesOptions {
  timeframe: StoredTimeframe;
  from?: Date;
  to?: Date;
  count?: number;
  priority?: CreditPriority;
}

export interface NormalizedCandleResult {
  provider: MarketProvider;
  timeframe: StoredTimeframe;
  completed: Candle[];
  forming: Candle | null;
  creditsUsed: number;
  providerTimestamp: string;
}

export interface LiveQuote {
  symbol: AurumSymbol;
  price: number;
  bid: number | null;
  ask: number | null;
  spread: number;
  bid_ask_available: boolean;
  spread_is_assumed: boolean;
  provider: MarketProvider;
  provider_timestamp: string;
  fetched_at: string;
  creditsUsed: number;
}

export interface MarketDataProvider {
  readonly name: MarketProvider;
  isConfigured(): boolean;
  fetchCandles(opts: FetchCandlesOptions): Promise<NormalizedCandleResult>;
  fetchLiveQuote(priority?: CreditPriority): Promise<LiveQuote>;
}

export class ProviderRequestError extends Error {
  readonly code:
    | "NOT_CONFIGURED"
    | "PROVIDER_ERROR"
    | "RATE_LIMITED"
    | "UNAVAILABLE";
  readonly retryable: boolean;
  readonly httpStatus?: number;
  readonly provider: MarketProvider;

  constructor(params: {
    provider: MarketProvider;
    code:
      | "NOT_CONFIGURED"
      | "PROVIDER_ERROR"
      | "RATE_LIMITED"
      | "UNAVAILABLE";
    message: string;
    retryable: boolean;
    httpStatus?: number;
  }) {
    super(params.message);
    this.name = "ProviderRequestError";
    this.provider = params.provider;
    this.code = params.code;
    this.retryable = params.retryable;
    this.httpStatus = params.httpStatus;
  }
}
