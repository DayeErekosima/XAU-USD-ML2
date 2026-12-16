export const SYMBOL = "XAU/USD" as const;
export const OANDA_SYMBOL = "XAU_USD" as const;

export const PREDICTION_HORIZONS = ["15min", "1h"] as const;
export const TIMEFRAMES = ["15min", "1h", "4h", "1d"] as const;
export const STORED_TIMEFRAMES = ["15min", "1d"] as const;

export const DATA_STATUSES = [
  "LIVE",
  "DELAYED",
  "STALE",
  "MARKET_CLOSED",
  "UNAVAILABLE",
  "NOT_CONFIGURED",
] as const;

export const MODEL_STATUSES = [
  "NOT_TRAINED",
  "TRAINING",
  "TRAINED",
  "STALE",
  "SCHEMA_MISMATCH",
  "FAILED",
] as const;

export const DECISIONS = ["BUY", "SELL", "NO_TRADE"] as const;

export const SIGNAL_TIERS = [
  "NONE",
  "WEAK",
  "MODERATE",
  "STRONG",
  "VERY_STRONG",
] as const;

export const API_ERROR_CODES = [
  "NOT_CONFIGURED",
  "NOT_IMPLEMENTED",
  "PROVIDER_ERROR",
  "RATE_LIMITED",
  "VALIDATION_ERROR",
  "NOT_FOUND",
  "UNAVAILABLE",
  "UNAUTHORIZED",
  "INTERNAL",
] as const;

export const WS_MESSAGE_TYPES = [
  "price",
  "candle_closed",
  "status",
  "heartbeat",
  "analysis_updated",
  "prediction",
  "prediction_evaluated",
  "models_reloaded",
  "commentary",
] as const;

export const MARKET_PROVIDERS = ["oanda", "twelvedata"] as const;

export const DISCLAIMER_TEXT =
  "Quantitative analysis tool — not financial advice." as const;

export const CONFIDENCE_DISCLAIMER_TEXT =
  "Confidence score (0–100) is a composite model agreement index — not probability of profit." as const;
