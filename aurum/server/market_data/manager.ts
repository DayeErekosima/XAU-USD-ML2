import type {
  CircuitState,
  MarketProvider,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import {
  ProviderRequestError,
  type CreditPriority,
  type FetchCandlesOptions,
  type LiveQuote,
  type MarketDataProvider,
  type NormalizedCandleResult,
} from "./provider.ts";

export const CIRCUIT_FAILURE_THRESHOLD = 5;
export const CIRCUIT_OPEN_DURATION_MS = 5 * 60 * 1000; // 5 minutes

export interface FailoverEventHook {
  onProviderError?: (
    provider: MarketProvider,
    message: string
  ) => Promise<void> | void;
  onProviderFailover?: (
    from: MarketProvider,
    to: MarketProvider,
    reason: string
  ) => Promise<void> | void;
}

export interface ProviderManagerState {
  active_provider: MarketProvider;
  fallback_active: boolean;
  configured: boolean;
  circuit_state: CircuitState;
  consecutive_failures: number;
  last_success_at: string | null;
  last_error: string | null;
}

/**
 * Coordinates primary (MARKET_DATA_PROVIDER) and fallback (MARKET_DATA_FALLBACK_PROVIDER)
 * market data providers with a deterministic 5-failure / 5-minute circuit breaker.
 */
export class MarketDataManager {
  private readonly providers: Record<MarketProvider, MarketDataProvider>;
  private readonly primaryName: MarketProvider;
  private readonly fallbackName: MarketProvider;

  private consecutiveFailures = 0;
  private circuitOpenedUntilMs: number | null = null;
  private fallbackActive = false;
  private lastSuccessAt: string | null = null;
  private lastError: string | null = null;

  constructor(
    config: AppConfig,
    providers: Record<MarketProvider, MarketDataProvider>,
    private readonly logger: Logger,
    private readonly hooks: FailoverEventHook = {},
    private readonly nowFn: () => number = () => Date.now()
  ) {
    this.providers = providers;
    this.primaryName = config.MARKET_DATA_PROVIDER;
    this.fallbackName = config.MARKET_DATA_FALLBACK_PROVIDER;
  }

  private isCircuitOpen(): boolean {
    if (this.circuitOpenedUntilMs === null) return false;
    if (this.nowFn() >= this.circuitOpenedUntilMs) {
      // Half-open recovery window expired -> close circuit and allow retry on primary
      this.circuitOpenedUntilMs = null;
      this.consecutiveFailures = 0;
      this.fallbackActive = false;
      return false;
    }
    return true;
  }

  private getPrimary(): MarketDataProvider {
    return this.providers[this.primaryName];
  }

  private getFallback(): MarketDataProvider | null {
    if (this.fallbackName === this.primaryName) return null;
    const candidate = this.providers[this.fallbackName];
    return candidate.isConfigured() ? candidate : null;
  }

  isAnyConfigured(): boolean {
    return (
      this.getPrimary().isConfigured() || this.getFallback() !== null
    );
  }

  getActiveProviderName(): MarketProvider {
    const primary = this.getPrimary();
    const fallback = this.getFallback();

    if (!primary.isConfigured() && fallback) {
      return fallback.name;
    }
    if (this.isCircuitOpen() && fallback) {
      return fallback.name;
    }
    return primary.name;
  }

  getState(): ProviderManagerState {
    const circuitOpen = this.isCircuitOpen();
    const active = this.getActiveProviderName();
    return {
      active_provider: active,
      fallback_active:
        this.fallbackActive ||
        (active !== this.primaryName && this.getFallback() !== null),
      configured: this.isAnyConfigured(),
      circuit_state: circuitOpen ? "OPEN" : "CLOSED",
      consecutive_failures: this.consecutiveFailures,
      last_success_at: this.lastSuccessAt,
      last_error: this.lastError,
    };
  }

  private async executeWithFailover<T>(
    operation: (provider: MarketDataProvider) => Promise<T>
  ): Promise<T> {
    const primary = this.getPrimary();
    const fallback = this.getFallback();

    if (!primary.isConfigured() && !fallback) {
      throw new ProviderRequestError({
        provider: this.primaryName,
        code: "NOT_CONFIGURED",
        message:
          "No market data provider is configured. Set OANDA_API_TOKEN + OANDA_ACCOUNT_ID or TWELVE_DATA_API_KEY.",
        retryable: false,
      });
    }

    // If primary is unconfigured or circuit is open, route directly to fallback if available
    if ((!primary.isConfigured() || this.isCircuitOpen()) && fallback) {
      this.fallbackActive = true;
      try {
        const res = await operation(fallback);
        this.lastSuccessAt = new Date(this.nowFn()).toISOString();
        return res;
      } catch (err) {
        const safeMsg = this.logger.redact(
          err instanceof Error ? err.message : String(err)
        );
        this.lastError = safeMsg;
        await this.hooks.onProviderError?.(fallback.name, safeMsg);
        throw err;
      }
    }

    if (this.isCircuitOpen() && !fallback) {
      throw new ProviderRequestError({
        provider: primary.name,
        code: "UNAVAILABLE",
        message: `Primary provider ${primary.name} circuit breaker is OPEN and no fallback provider is configured.`,
        retryable: true,
      });
    }

    // Attempt primary provider
    try {
      const result = await operation(primary);
      this.consecutiveFailures = 0;
      this.circuitOpenedUntilMs = null;
      this.fallbackActive = false;
      this.lastSuccessAt = new Date(this.nowFn()).toISOString();
      this.lastError = null;
      return result;
    } catch (err) {
      const safeMsg = this.logger.redact(
        err instanceof Error ? err.message : String(err)
      );
      this.consecutiveFailures += 1;
      this.lastError = safeMsg;
      this.logger.warn("Primary market data provider failure", {
        provider: primary.name,
        consecutive_failures: this.consecutiveFailures,
        error: safeMsg,
      });
      await this.hooks.onProviderError?.(primary.name, safeMsg);

      if (this.consecutiveFailures >= CIRCUIT_FAILURE_THRESHOLD) {
        this.circuitOpenedUntilMs = this.nowFn() + CIRCUIT_OPEN_DURATION_MS;
        this.logger.error("Opening circuit breaker for primary provider", {
          provider: primary.name,
          open_for_ms: CIRCUIT_OPEN_DURATION_MS,
        });

        if (fallback) {
          this.fallbackActive = true;
          await this.hooks.onProviderFailover?.(
            primary.name,
            fallback.name,
            `Circuit opened after ${this.consecutiveFailures} consecutive failures: ${safeMsg}`
          );
          const fallbackRes = await operation(fallback);
          this.lastSuccessAt = new Date(this.nowFn()).toISOString();
          return fallbackRes;
        }
      }

      throw err;
    }
  }

  fetchCandles(opts: FetchCandlesOptions): Promise<NormalizedCandleResult> {
    return this.executeWithFailover((provider) => provider.fetchCandles(opts));
  }

  fetchLiveQuote(priority?: CreditPriority): Promise<LiveQuote> {
    return this.executeWithFailover((provider) =>
      provider.fetchLiveQuote(priority)
    );
  }
}
