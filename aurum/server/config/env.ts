import { z } from "zod";
import type { ConfigStatus, MarketProvider } from "../../shared/contracts.ts";

const optionalTrimmedString = z
  .string()
  .optional()
  .transform((value) => {
    if (typeof value !== "string") return undefined;
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : undefined;
  });

const optionalPositiveInt = z
  .union([z.string(), z.number()])
  .optional()
  .transform((value) => {
    if (value === undefined || value === "") return undefined;
    const parsed = Number(value);
    return Number.isInteger(parsed) && parsed > 0 ? parsed : undefined;
  });

const envBoolean = (fallback: boolean) =>
  z
    .union([z.string(), z.boolean()])
    .optional()
    .transform((value) => {
      if (typeof value === "boolean") return value;
      if (typeof value !== "string" || value.trim() === "") return fallback;
      const lower = value.trim().toLowerCase();
      if (lower === "true" || lower === "1" || lower === "yes") return true;
      if (lower === "false" || lower === "0" || lower === "no") return false;
      return fallback;
    });

const envSchema = z.object({
  NODE_ENV: z
    .enum(["development", "test", "production"])
    .optional()
    .default("development"),
  PORT: z
    .union([z.string(), z.number()])
    .optional()
    .transform((value) => {
      if (value === undefined || value === "") return 8080;
      const parsed = Number(value);
      return Number.isInteger(parsed) && parsed > 0 && parsed <= 65535
        ? parsed
        : 8080;
    }),
  APP_VERSION: optionalTrimmedString.transform((v) => v ?? "0.4.0"),
  MARKET_DATA_PROVIDER: z
    .enum(["oanda", "twelvedata"])
    .optional()
    .default("oanda"),
  MARKET_DATA_FALLBACK_PROVIDER: z
    .enum(["oanda", "twelvedata"])
    .optional()
    .default("twelvedata"),
  OANDA_API_TOKEN: optionalTrimmedString,
  OANDA_ACCOUNT_ID: optionalTrimmedString,
  OANDA_ENV: z.enum(["practice", "live"]).optional().default("practice"),
  OANDA_STREAM_ENABLED: envBoolean(false),
  CAPITAL_ENV: z.enum(["demo", "live"]).optional().default("demo"),
  CAPITAL_API_KEY: optionalTrimmedString,
  CAPITAL_IDENTIFIER: optionalTrimmedString,
  CAPITAL_PASSWORD: optionalTrimmedString,
  AUTO_TRADE_ON_BOOT: envBoolean(false),
  TWELVE_DATA_API_KEY: optionalTrimmedString,
  TWELVE_DATA_PLAN: z.enum(["free", "grow", "pro"]).optional().default("free"),
  TWELVE_DATA_CREDITS_PER_MIN: optionalPositiveInt,
  TWELVE_DATA_CREDITS_PER_DAY: optionalPositiveInt,
  TWELVE_DATA_WS_ENABLED: envBoolean(false),
  WS_PUSH_INTERVAL_MS: z
    .union([z.string(), z.number()])
    .optional()
    .transform((value) => {
      if (value === undefined || value === "") return 2000;
      const parsed = Number(value);
      return Number.isInteger(parsed) && parsed >= 500 && parsed <= 30000
        ? parsed
        : 2000;
    }),
  SCHEDULER_MODE: z
    .enum(["internal", "external"])
    .optional()
    .default("internal"),
  POLL_INTERVAL_SECONDS: optionalPositiveInt,
  STALE_AFTER_SECONDS: optionalPositiveInt,
  ASSUMED_SPREAD_USD: z
    .union([z.string(), z.number()])
    .optional()
    .transform((value) => {
      if (value === undefined || value === "") return 0.3;
      const parsed = Number(value);
      return Number.isFinite(parsed) && parsed > 0 ? parsed : 0.3;
    }),
  BACKFILL_YEARS: z
    .union([z.string(), z.number()])
    .optional()
    .transform((value) => {
      if (value === undefined || value === "") return 3;
      const parsed = Number(value);
      return Number.isInteger(parsed) && parsed >= 1 && parsed <= 10
        ? parsed
        : 3;
    }),
  ML_SERVICE_URL: optionalTrimmedString.transform((v) =>
    (v ?? "http://localhost:8001").replace(/\/+$/, "")
  ),
  ML_SERVICE_TOKEN: optionalTrimmedString,
  FINNHUB_API_KEY: optionalTrimmedString,
  FRED_API_KEY: optionalTrimmedString,
  EVENT_RISK_BEFORE_MIN: z
    .union([z.string(), z.number()])
    .optional()
    .transform((value) => {
      if (value === undefined || value === "") return 30;
      const parsed = Number(value);
      return Number.isInteger(parsed) && parsed >= 1 && parsed <= 240
        ? parsed
        : 30;
    }),
  EVENT_RISK_AFTER_MIN: z
    .union([z.string(), z.number()])
    .optional()
    .transform((value) => {
      if (value === undefined || value === "") return 30;
      const parsed = Number(value);
      return Number.isInteger(parsed) && parsed >= 1 && parsed <= 240
        ? parsed
        : 30;
    }),
  DATABASE_URL: optionalTrimmedString,
  DATABASE_SSL: z
    .enum(["auto", "true", "false", "require", "disable"])
    .optional()
    .default("auto"),
  GEMINI_API_KEY: optionalTrimmedString,
  ADMIN_TOKEN: optionalTrimmedString,
  INTERNAL_CRON_SECRET: optionalTrimmedString,
});

export type AppConfig = z.infer<typeof envSchema>;

function pickValidEnum<T extends string>(
  raw: string | undefined,
  allowed: readonly T[],
  fallback: T
): T {
  if (!raw) return fallback;
  const normalized = raw.trim().toLowerCase() as T;
  return allowed.includes(normalized) ? normalized : fallback;
}

/**
 * Loads and validates gateway environment configuration.
 * Missing secrets or malformed optional settings never crash the server;
 * invalid enums fall back safely to documented defaults while recording warnings.
 */
export function loadConfig(
  rawEnv: Record<string, string | undefined> = process.env
): { config: AppConfig; warnings: string[] } {
  const warnings: string[] = [];

  const sanitizedInput = {
    NODE_ENV: pickValidEnum(
      rawEnv.NODE_ENV,
      ["development", "test", "production"] as const,
      "development"
    ),
    PORT: rawEnv.PORT,
    APP_VERSION: rawEnv.APP_VERSION,
    MARKET_DATA_PROVIDER: pickValidEnum(
      rawEnv.MARKET_DATA_PROVIDER,
      ["oanda", "twelvedata"] as const,
      "oanda"
    ),
    MARKET_DATA_FALLBACK_PROVIDER: pickValidEnum(
      rawEnv.MARKET_DATA_FALLBACK_PROVIDER,
      ["oanda", "twelvedata"] as const,
      "twelvedata"
    ),
    OANDA_API_TOKEN: rawEnv.OANDA_API_TOKEN,
    OANDA_ACCOUNT_ID: rawEnv.OANDA_ACCOUNT_ID,
    OANDA_ENV: pickValidEnum(
      rawEnv.OANDA_ENV,
      ["practice", "live"] as const,
      "practice"
    ),
    OANDA_STREAM_ENABLED: rawEnv.OANDA_STREAM_ENABLED,
    CAPITAL_ENV: pickValidEnum(
      rawEnv.CAPITAL_ENV,
      ["demo", "live"] as const,
      "demo"
    ),
    CAPITAL_API_KEY: rawEnv.CAPITAL_API_KEY,
    CAPITAL_IDENTIFIER: rawEnv.CAPITAL_IDENTIFIER,
    CAPITAL_PASSWORD: rawEnv.CAPITAL_PASSWORD,
    TWELVE_DATA_API_KEY: rawEnv.TWELVE_DATA_API_KEY,
    TWELVE_DATA_PLAN: pickValidEnum(
      rawEnv.TWELVE_DATA_PLAN,
      ["free", "grow", "pro"] as const,
      "free"
    ),
    TWELVE_DATA_CREDITS_PER_MIN: rawEnv.TWELVE_DATA_CREDITS_PER_MIN,
    TWELVE_DATA_CREDITS_PER_DAY: rawEnv.TWELVE_DATA_CREDITS_PER_DAY,
    TWELVE_DATA_WS_ENABLED: rawEnv.TWELVE_DATA_WS_ENABLED,
    WS_PUSH_INTERVAL_MS: rawEnv.WS_PUSH_INTERVAL_MS,
    SCHEDULER_MODE: pickValidEnum(
      rawEnv.SCHEDULER_MODE,
      ["internal", "external"] as const,
      "internal"
    ),
    POLL_INTERVAL_SECONDS: rawEnv.POLL_INTERVAL_SECONDS,
    STALE_AFTER_SECONDS: rawEnv.STALE_AFTER_SECONDS,
    ASSUMED_SPREAD_USD: rawEnv.ASSUMED_SPREAD_USD,
    BACKFILL_YEARS: rawEnv.BACKFILL_YEARS,
    ML_SERVICE_URL: rawEnv.ML_SERVICE_URL,
    ML_SERVICE_TOKEN: rawEnv.ML_SERVICE_TOKEN,
    FINNHUB_API_KEY: rawEnv.FINNHUB_API_KEY,
    FRED_API_KEY: rawEnv.FRED_API_KEY,
    EVENT_RISK_BEFORE_MIN: rawEnv.EVENT_RISK_BEFORE_MIN,
    EVENT_RISK_AFTER_MIN: rawEnv.EVENT_RISK_AFTER_MIN,
    DATABASE_URL: rawEnv.DATABASE_URL,
    DATABASE_SSL: pickValidEnum(
      rawEnv.DATABASE_SSL,
      ["auto", "true", "false", "require", "disable"] as const,
      "auto"
    ),
    GEMINI_API_KEY: rawEnv.GEMINI_API_KEY,
    ADMIN_TOKEN: rawEnv.ADMIN_TOKEN,
    INTERNAL_CRON_SECRET: rawEnv.INTERNAL_CRON_SECRET,
  };

  if (
    rawEnv.MARKET_DATA_PROVIDER &&
    rawEnv.MARKET_DATA_PROVIDER.trim().toLowerCase() !==
      sanitizedInput.MARKET_DATA_PROVIDER
  ) {
    warnings.push(
      `Invalid MARKET_DATA_PROVIDER value; defaulted to "${sanitizedInput.MARKET_DATA_PROVIDER}".`
    );
  }

  if (
    rawEnv.OANDA_ENV &&
    rawEnv.OANDA_ENV.trim().toLowerCase() !== sanitizedInput.OANDA_ENV
  ) {
    warnings.push(
      `Invalid OANDA_ENV value; defaulted to "${sanitizedInput.OANDA_ENV}".`
    );
  }

  if (rawEnv.PORT !== undefined && rawEnv.PORT !== "") {
    const parsed = Number(rawEnv.PORT);
    if (!Number.isInteger(parsed) || parsed <= 0 || parsed > 65535) {
      warnings.push(`Invalid PORT value; defaulted to 8080.`);
    }
  }

  if (
    rawEnv.TWELVE_DATA_PLAN &&
    rawEnv.TWELVE_DATA_PLAN.trim().toLowerCase() !==
      sanitizedInput.TWELVE_DATA_PLAN
  ) {
    warnings.push(
      `Invalid TWELVE_DATA_PLAN value; defaulted to "${sanitizedInput.TWELVE_DATA_PLAN}".`
    );
  }

  if (
    rawEnv.SCHEDULER_MODE &&
    rawEnv.SCHEDULER_MODE.trim().toLowerCase() !==
      sanitizedInput.SCHEDULER_MODE
  ) {
    warnings.push(
      `Invalid SCHEDULER_MODE value; defaulted to "${sanitizedInput.SCHEDULER_MODE}".`
    );
  }

  if (
    rawEnv.WS_PUSH_INTERVAL_MS !== undefined &&
    rawEnv.WS_PUSH_INTERVAL_MS !== ""
  ) {
    const parsed = Number(rawEnv.WS_PUSH_INTERVAL_MS);
    if (!Number.isInteger(parsed) || parsed < 500 || parsed > 30000) {
      warnings.push("Invalid WS_PUSH_INTERVAL_MS value; defaulted to 2000.");
    }
  }

  if (
    rawEnv.ASSUMED_SPREAD_USD !== undefined &&
    rawEnv.ASSUMED_SPREAD_USD !== ""
  ) {
    const parsed = Number(rawEnv.ASSUMED_SPREAD_USD);
    if (!Number.isFinite(parsed) || parsed <= 0) {
      warnings.push("Invalid ASSUMED_SPREAD_USD value; defaulted to 0.30.");
    }
  }

  if (rawEnv.BACKFILL_YEARS !== undefined && rawEnv.BACKFILL_YEARS !== "") {
    const parsed = Number(rawEnv.BACKFILL_YEARS);
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > 10) {
      warnings.push("Invalid BACKFILL_YEARS value; defaulted to 3.");
    }
  }

  const parsed = envSchema.parse(sanitizedInput);
  return { config: parsed, warnings };
}

export function getEffectivePollSeconds(
  config: AppConfig,
  activeProvider: MarketProvider
): number {
  if (config.POLL_INTERVAL_SECONDS !== undefined) {
    return config.POLL_INTERVAL_SECONDS;
  }
  return activeProvider === "oanda" ? 15 : 180;
}

export function getEffectiveStaleAfterSeconds(
  config: AppConfig,
  activeProvider: MarketProvider
): number {
  if (config.STALE_AFTER_SECONDS !== undefined) {
    return config.STALE_AFTER_SECONDS;
  }
  const poll = getEffectivePollSeconds(config, activeProvider);
  return Math.max(2 * poll, 120);
}

export function buildConfigStatus(config: AppConfig): ConfigStatus {
  const oandaConfigured = Boolean(
    config.OANDA_API_TOKEN && config.OANDA_ACCOUNT_ID
  );
  const twelveDataConfigured = Boolean(config.TWELVE_DATA_API_KEY);

  let activeProvider: MarketProvider = config.MARKET_DATA_PROVIDER;
  if (
    activeProvider === "oanda" &&
    !oandaConfigured &&
    twelveDataConfigured &&
    config.MARKET_DATA_FALLBACK_PROVIDER === "twelvedata"
  ) {
    activeProvider = "twelvedata";
  }

  return {
    activeProvider,
    fallbackProvider: config.MARKET_DATA_FALLBACK_PROVIDER,
    oandaEnv: config.OANDA_ENV,
    oanda: oandaConfigured,
    twelveData: twelveDataConfigured,
    database: Boolean(config.DATABASE_URL),
    gemini: Boolean(config.GEMINI_API_KEY),
    adminToken: Boolean(config.ADMIN_TOKEN),
    mlService: Boolean(config.ML_SERVICE_URL && config.ML_SERVICE_TOKEN),
    finnhub: Boolean(config.FINNHUB_API_KEY),
    fred: Boolean(config.FRED_API_KEY),
  };
}

export function extractSecretValues(config: AppConfig): string[] {
  const secrets = new Set<string>();
  const directFields = [
    config.OANDA_API_TOKEN,
    config.OANDA_ACCOUNT_ID,
    config.CAPITAL_API_KEY,
    config.CAPITAL_PASSWORD,
    config.TWELVE_DATA_API_KEY,
    config.ML_SERVICE_TOKEN,
    config.FINNHUB_API_KEY,
    config.FRED_API_KEY,
    config.GEMINI_API_KEY,
    config.ADMIN_TOKEN,
    config.INTERNAL_CRON_SECRET,
    config.DATABASE_URL,
  ];

  for (const field of directFields) {
    if (field && field.length >= 4) {
      secrets.add(field);
    }
  }

  if (config.DATABASE_URL) {
    try {
      const parsed = new URL(config.DATABASE_URL);
      if (parsed.password && parsed.password.length >= 2) {
        secrets.add(parsed.password);
        secrets.add(decodeURIComponent(parsed.password));
      }
    } catch {
      // Ignore malformed URL here; full string is already in secrets set
    }
  }

  return Array.from(secrets);
}
