import { z } from "zod";
import type {
  AnalysisSnapshotPayload,
  ApiErrorCode,
  Horizon,
  IndicatorCatalogPayload,
  IndicatorsLatestPayload,
  IndicatorsSeriesPayload,
  LevelsPayload,
  MlHealthPayload,
  MlServiceHealthSummary,
  MtfAnalysisPayload,
  PatternsPayload,
  RegimeSeriesPayload,
  StructurePayload,
  Timeframe,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";

export const ML_CLIENT_TIMEOUT_MS = 8_000;
export const ML_CIRCUIT_FAILURE_THRESHOLD = 5;
export const ML_CIRCUIT_OPEN_MS = 60_000;
const MAX_CACHE_ENTRIES = 250;

export class MlClientError extends Error {
  constructor(
    public readonly code: ApiErrorCode,
    message: string,
    public readonly retryable: boolean,
    public readonly httpStatus?: number
  ) {
    super(message);
    this.name = "MlClientError";
  }
}

export interface MlClientOptions {
  fetchFn?: typeof fetch;
  timeoutMs?: number;
  circuitFailureThreshold?: number;
  circuitOpenMs?: number;
  nowFn?: () => number;
}

const mlHealthSchema = z
  .object({
    service: z.string().optional().default("ml-service"),
    status: z.string().optional().default("ok"),
    version: z.string().optional(),
    uptime_s: z.number().optional(),
    models_loaded: z.boolean().optional(),
    database_ok: z.boolean().optional(),
  })
  .passthrough();

const indicatorValueSchema = z.union([
  z.number(),
  z.string(),
  z.boolean(),
  z.null(),
]);

const indicatorsLatestSchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]),
  as_of_candle: z.string().nullable().optional().default(null),
  volume_type: z.enum(["none", "tick"]).optional().default("none"),
  values: z.record(z.string(), indicatorValueSchema).default({}),
});

const indicatorsSeriesSchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]),
  names: z.array(z.string()).default([]),
  points: z
    .array(
      z.object({
        timestamp: z.string(),
        values: z.record(z.string(), z.number().nullable()).default({}),
      })
    )
    .default([]),
});

const indicatorCatalogSchema = z.object({
  indicators: z
    .array(
      z.object({
        name: z.string(),
        label: z.string(),
        category: z.enum(["trend", "momentum", "volatility", "volume"]),
        description: z.string(),
        requires_volume: z.boolean().optional(),
      })
    )
    .default([]),
});

const analysisSnapshotSchema = z.object({
  timeframe: z.enum(["15min", "1h"]),
  as_of_candle: z.string().nullable().optional().default(null),
  regime: z.string().nullable().optional().default(null),
  volatility_regime: z.string().nullable().optional().default(null),
  trend_bias: z
    .enum(["BULLISH", "BEARISH", "NEUTRAL", "UNKNOWN"])
    .optional()
    .default("UNKNOWN"),
  indicators: z.record(z.string(), indicatorValueSchema).default({}),
  volume_type: z.enum(["none", "tick"]).optional().default("none"),
  structure_trend: z
    .enum(["BULLISH", "BEARISH", "RANGING", "UNKNOWN"])
    .optional()
    .default("UNKNOWN"),
  nearest_support: z.number().nullable().optional().default(null),
  nearest_resistance: z.number().nullable().optional().default(null),
});

const patternsSchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]),
  patterns: z
    .array(
      z.object({
        timestamp: z.string(),
        timeframe: z.enum(["15min", "1h", "4h", "1d"]),
        pattern: z.string(),
        direction: z.enum(["BULLISH", "BEARISH", "NEUTRAL"]),
        strength: z.number().nullable().optional().default(null),
        price: z.number().nullable().optional(),
      })
    )
    .default([]),
});

const levelsSchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]),
  as_of_candle: z.string().nullable().optional().default(null),
  pdh: z.number().nullable().optional().default(null),
  pdl: z.number().nullable().optional().default(null),
  levels: z
    .array(
      z.object({
        id: z.string().optional(),
        kind: z.enum([
          "SUPPORT",
          "RESISTANCE",
          "PDH",
          "PDL",
          "PIVOT",
          "PSYCHOLOGICAL",
        ]),
        price: z.number(),
        zone_low: z.number().nullable().optional(),
        zone_high: z.number().nullable().optional(),
        touches: z.number().nullable().optional(),
        strength: z.number().nullable().optional(),
        timeframe: z.enum(["15min", "1h", "4h", "1d"]).optional(),
        label: z.string().optional(),
      })
    )
    .default([]),
  zones: z
    .array(
      z.object({
        id: z.string().optional(),
        kind: z.enum(["SUPPLY", "DEMAND"]),
        low: z.number(),
        high: z.number(),
        created_at: z.string(),
        mitigated: z.boolean().optional(),
        strength: z.number().nullable().optional(),
      })
    )
    .default([]),
});

const structureSchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]),
  as_of_candle: z.string().nullable().optional().default(null),
  trend: z
    .enum(["BULLISH", "BEARISH", "RANGING", "UNKNOWN"])
    .optional()
    .default("UNKNOWN"),
  swings: z
    .array(
      z.object({
        timestamp: z.string(),
        price: z.number(),
        kind: z.enum(["HH", "HL", "LH", "LL", "HIGH", "LOW"]),
      })
    )
    .default([]),
  breaks: z
    .array(
      z.object({
        timestamp: z.string(),
        kind: z.enum(["BOS", "CHOCH"]),
        direction: z.enum(["BULLISH", "BEARISH"]),
        level: z.number(),
      })
    )
    .default([]),
});

const regimeSeriesSchema = z.object({
  timeframe: z.enum(["15min", "1h", "4h", "1d"]),
  current_regime: z.string().nullable().optional().default(null),
  series: z
    .array(
      z.object({
        timestamp: z.string(),
        regime: z.string(),
        volatility_state: z.string().nullable().optional(),
        trend_strength: z.number().nullable().optional(),
      })
    )
    .default([]),
});

const mtfSchema = z.object({
  as_of_candle: z.string().nullable().optional().default(null),
  overall_alignment: z
    .enum([
      "STRONG_BULLISH",
      "BULLISH",
      "MIXED",
      "BEARISH",
      "STRONG_BEARISH",
      "UNKNOWN",
    ])
    .optional()
    .default("UNKNOWN"),
  alignment_score: z.number().nullable().optional().default(null),
  daily_bias: z
    .enum(["BULLISH", "BEARISH", "NEUTRAL", "UNKNOWN"])
    .optional()
    .default("UNKNOWN"),
  countertrend_alert: z.boolean().optional().default(false),
  countertrend_message: z.string().nullable().optional().default(null),
  timeframes: z
    .array(
      z.object({
        timeframe: z.enum(["15min", "1h", "4h", "1d"]),
        trend_score: z.number().nullable().optional().default(null),
        bias: z
          .enum(["BULLISH", "BEARISH", "NEUTRAL", "UNKNOWN"])
          .optional()
          .default("UNKNOWN"),
        ema_alignment: z.string().nullable().optional().default(null),
        rsi_14: z.number().nullable().optional().default(null),
        adx_14: z.number().nullable().optional().default(null),
        supertrend: z.enum(["BULLISH", "BEARISH"]).nullable().optional().default(null),
        regime: z.string().nullable().optional().default(null),
        as_of_candle: z.string().nullable().optional().default(null),
      })
    )
    .default([]),
});

/**
 * Unwraps either a direct payload from ml-service or an AURUM `{ ok, data }` envelope.
 */
function unwrapPayload(raw: unknown): unknown {
  if (
    raw &&
    typeof raw === "object" &&
    !Array.isArray(raw) &&
    "ok" in raw &&
    "data" in raw
  ) {
    const rec = raw as { ok?: unknown; data?: unknown; error?: { message?: string } };
    if (rec.ok === false) {
      throw new MlClientError(
        "UNAVAILABLE",
        rec.error?.message ?? "ml-service returned an error response.",
        true
      );
    }
    return rec.data;
  }
  return raw;
}

export class MlServiceClient {
  private readonly fetchFn: typeof fetch;
  private readonly timeoutMs: number;
  private readonly failureThreshold: number;
  private readonly circuitOpenMs: number;
  private readonly nowFn: () => number;

  private consecutiveFailures = 0;
  private circuitOpenUntilMs = 0;
  private readonly cache = new Map<string, unknown>();

  constructor(
    private readonly config: AppConfig,
    private readonly logger: Logger,
    options: MlClientOptions = {}
  ) {
    this.fetchFn = options.fetchFn ?? fetch;
    this.timeoutMs = options.timeoutMs ?? ML_CLIENT_TIMEOUT_MS;
    this.failureThreshold =
      options.circuitFailureThreshold ?? ML_CIRCUIT_FAILURE_THRESHOLD;
    this.circuitOpenMs = options.circuitOpenMs ?? ML_CIRCUIT_OPEN_MS;
    this.nowFn = options.nowFn ?? (() => Date.now());
  }

  isConfigured(): boolean {
    return Boolean(this.config.ML_SERVICE_URL && this.config.ML_SERVICE_TOKEN);
  }

  isCircuitOpen(): boolean {
    return this.nowFn() < this.circuitOpenUntilMs;
  }

  getCircuitState(): {
    open: boolean;
    consecutiveFailures: number;
    openUntilMs: number;
  } {
    return {
      open: this.isCircuitOpen(),
      consecutiveFailures: this.consecutiveFailures,
      openUntilMs: this.circuitOpenUntilMs,
    };
  }

  clearCache(): void {
    this.cache.clear();
  }

  private setCache(key: string, value: unknown): void {
    if (this.cache.size >= MAX_CACHE_ENTRIES) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey !== undefined) {
        this.cache.delete(oldestKey);
      }
    }
    this.cache.set(key, value);
  }

  private recordSuccess(): void {
    this.consecutiveFailures = 0;
    this.circuitOpenUntilMs = 0;
  }

  private recordFailure(): void {
    this.consecutiveFailures += 1;
    if (this.consecutiveFailures >= this.failureThreshold) {
      this.circuitOpenUntilMs = this.nowFn() + this.circuitOpenMs;
      this.logger.warn("ml-service circuit breaker opened", {
        consecutive_failures: this.consecutiveFailures,
        open_for_ms: this.circuitOpenMs,
      });
    }
  }

  private async requestJson<T>(params: {
    path: string;
    query?: Record<string, string | number | undefined>;
    schema: z.ZodType<T>;
    cacheKey?: string;
  }): Promise<{ data: T; latencyMs: number; cached: boolean }> {
    if (!this.isConfigured()) {
      throw new MlClientError(
        "NOT_CONFIGURED",
        "ML_SERVICE_URL and ML_SERVICE_TOKEN must be configured on the gateway.",
        false
      );
    }

    if (params.cacheKey && this.cache.has(params.cacheKey)) {
      return {
        data: this.cache.get(params.cacheKey) as T,
        latencyMs: 0,
        cached: true,
      };
    }

    if (this.isCircuitOpen()) {
      const remainingSec = Math.max(
        1,
        Math.ceil((this.circuitOpenUntilMs - this.nowFn()) / 1000)
      );
      throw new MlClientError(
        "UNAVAILABLE",
        `ml-service circuit breaker is open after repeated failures (retry in ~${remainingSec}s).`,
        true
      );
    }

    const url = new URL(`${this.config.ML_SERVICE_URL}${params.path}`);
    if (params.query) {
      for (const [k, v] of Object.entries(params.query)) {
        if (v !== undefined && v !== "") {
          url.searchParams.set(k, String(v));
        }
      }
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    const startMs = performance.now();

    try {
      const response = await this.fetchFn(url.toString(), {
        method: "GET",
        headers: {
          Accept: "application/json",
          "X-Service-Token": this.config.ML_SERVICE_TOKEN ?? "",
        },
        signal: controller.signal,
      });

      const latencyMs = Math.round((performance.now() - startMs) * 100) / 100;

      if (response.status === 401 || response.status === 403) {
        this.recordFailure();
        throw new MlClientError(
          "UNAVAILABLE",
          `ml-service rejected X-Service-Token (HTTP ${response.status}).`,
          false,
          response.status
        );
      }

      if (!response.ok) {
        this.recordFailure();
        const body = await response.text().catch(() => "");
        throw new MlClientError(
          "UNAVAILABLE",
          `ml-service returned HTTP ${response.status}: ${this.logger.redact(body.slice(0, 180))}`,
          response.status >= 500 || response.status === 429,
          response.status
        );
      }

      let json: unknown;
      try {
        json = await response.json();
      } catch {
        this.recordFailure();
        throw new MlClientError(
          "UNAVAILABLE",
          "ml-service returned invalid JSON payload.",
          true
        );
      }

      const unwrapped = unwrapPayload(json);
      const parsed = params.schema.safeParse(unwrapped);
      if (!parsed.success) {
        this.recordFailure();
        throw new MlClientError(
          "UNAVAILABLE",
          `ml-service schema validation failed for ${params.path}: ${parsed.error.issues
            .slice(0, 3)
            .map((i) => `${i.path.join(".")}: ${i.message}`)
            .join("; ")}`,
          false
        );
      }

      this.recordSuccess();
      if (params.cacheKey) {
        this.setCache(params.cacheKey, parsed.data);
      }
      return { data: parsed.data, latencyMs, cached: false };
    } catch (err) {
      if (err instanceof MlClientError) {
        throw err;
      }
      this.recordFailure();
      const isAbort =
        err instanceof Error &&
        (err.name === "AbortError" || err.message.includes("aborted"));
      throw new MlClientError(
        "UNAVAILABLE",
        isAbort
          ? `ml-service request timed out after ${this.timeoutMs}ms (${params.path}).`
          : `ml-service unreachable: ${this.logger.redact(
              err instanceof Error ? err.message : String(err)
            )}`,
        true
      );
    } finally {
      clearTimeout(timer);
    }
  }

  async getHealth(): Promise<MlHealthPayload> {
    const res = await this.requestJson({
      path: "/v1/health",
      schema: mlHealthSchema,
    });
    return {
      ...res.data,
      latency_ms: res.latencyMs,
    };
  }

  async getHealthSummary(): Promise<MlServiceHealthSummary> {
    if (!this.isConfigured()) {
      return { configured: false, status: "NOT_CONFIGURED", latency_ms: null };
    }
    if (this.isCircuitOpen()) {
      return { configured: true, status: "UNAVAILABLE", latency_ms: null };
    }
    try {
      const health = await this.getHealth();
      return {
        configured: true,
        status: "HEALTHY",
        latency_ms: health.latency_ms,
      };
    } catch {
      return { configured: true, status: "UNAVAILABLE", latency_ms: null };
    }
  }

  async getIndicatorsLatest(
    timeframe: Timeframe,
    latestCandleTs: string | null
  ): Promise<IndicatorsLatestPayload> {
    const cacheKey = latestCandleTs
      ? `indicators/latest|${timeframe}|${latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/indicators/latest",
      query: { timeframe },
      schema: indicatorsLatestSchema,
      cacheKey,
    });
    return res.data;
  }

  async getIndicatorsSeries(opts: {
    timeframe: Timeframe;
    names?: string;
    start?: string;
    end?: string;
    limit?: number;
    latestCandleTs: string | null;
  }): Promise<IndicatorsSeriesPayload> {
    const cacheKey = opts.latestCandleTs
      ? `indicators/series|${opts.timeframe}|${opts.names ?? ""}|${opts.start ?? ""}|${opts.end ?? ""}|${opts.limit ?? ""}|${opts.latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/indicators/series",
      query: {
        timeframe: opts.timeframe,
        names: opts.names,
        start: opts.start,
        end: opts.end,
        limit: opts.limit,
      },
      schema: indicatorsSeriesSchema,
      cacheKey,
    });
    return res.data;
  }

  async getIndicatorCatalog(): Promise<IndicatorCatalogPayload> {
    const res = await this.requestJson({
      path: "/v1/indicators/catalog",
      schema: indicatorCatalogSchema,
      cacheKey: "indicators/catalog|static",
    });
    return res.data;
  }

  async getSnapshot(
    timeframe: Horizon,
    latestCandleTs: string | null
  ): Promise<AnalysisSnapshotPayload> {
    const cacheKey = latestCandleTs
      ? `analysis/snapshot|${timeframe}|${latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/analysis/snapshot",
      query: { timeframe },
      schema: analysisSnapshotSchema,
      cacheKey,
    });
    return res.data;
  }

  async getPatterns(opts: {
    timeframe: Timeframe;
    start?: string;
    end?: string;
    latestCandleTs: string | null;
  }): Promise<PatternsPayload> {
    const cacheKey = opts.latestCandleTs
      ? `analysis/patterns|${opts.timeframe}|${opts.start ?? ""}|${opts.end ?? ""}|${opts.latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/analysis/patterns",
      query: {
        timeframe: opts.timeframe,
        start: opts.start,
        end: opts.end,
      },
      schema: patternsSchema,
      cacheKey,
    });
    return res.data;
  }

  async getLevels(
    timeframe: Timeframe,
    latestCandleTs: string | null
  ): Promise<LevelsPayload> {
    const cacheKey = latestCandleTs
      ? `analysis/levels|${timeframe}|${latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/analysis/levels",
      query: { timeframe },
      schema: levelsSchema,
      cacheKey,
    });
    return res.data;
  }

  async getStructure(opts: {
    timeframe: Timeframe;
    start?: string;
    end?: string;
    latestCandleTs: string | null;
  }): Promise<StructurePayload> {
    const cacheKey = opts.latestCandleTs
      ? `analysis/structure|${opts.timeframe}|${opts.start ?? ""}|${opts.end ?? ""}|${opts.latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/analysis/structure",
      query: {
        timeframe: opts.timeframe,
        start: opts.start,
        end: opts.end,
      },
      schema: structureSchema,
      cacheKey,
    });
    return res.data;
  }

  async getRegimeSeries(opts: {
    timeframe: Timeframe;
    start?: string;
    end?: string;
    latestCandleTs: string | null;
  }): Promise<RegimeSeriesPayload> {
    const cacheKey = opts.latestCandleTs
      ? `analysis/regime|${opts.timeframe}|${opts.start ?? ""}|${opts.end ?? ""}|${opts.latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/analysis/regime/series",
      query: {
        timeframe: opts.timeframe,
        start: opts.start,
        end: opts.end,
      },
      schema: regimeSeriesSchema,
      cacheKey,
    });
    return res.data;
  }

  async getMtf(latestCandleTs: string | null): Promise<MtfAnalysisPayload> {
    const cacheKey = latestCandleTs
      ? `analysis/mtf|all|${latestCandleTs}`
      : undefined;
    const res = await this.requestJson({
      path: "/v1/analysis/mtf",
      schema: mtfSchema,
      cacheKey,
    });
    return res.data;
  }
}
