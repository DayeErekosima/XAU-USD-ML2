import { SYMBOL } from "../../shared/constants.ts";
import type {
  ApiErrorCode,
  ApiErrorEnvelope,
  ApiMeta,
  ApiSuccessEnvelope,
  DataStatus,
} from "../../shared/contracts.ts";

export function utcNow(): string {
  return new Date().toISOString();
}

export function buildMeta(overrides: Partial<ApiMeta> = {}): ApiMeta {
  const now = utcNow();
  return {
    symbol: SYMBOL,
    data_status: overrides.data_status ?? "NOT_CONFIGURED",
    source: overrides.source ?? "gateway",
    as_of: overrides.as_of ?? now,
    generated_at: overrides.generated_at ?? now,
    notes: overrides.notes ?? [],
  };
}

export function ok<T>(
  data: T,
  metaOverrides: Partial<ApiMeta> = {}
): ApiSuccessEnvelope<T> {
  return {
    ok: true,
    data,
    meta: buildMeta(metaOverrides),
  };
}

export function fail(
  code: ApiErrorCode,
  message: string,
  options: {
    retryable?: boolean;
    meta?: Partial<ApiMeta>;
  } = {}
): ApiErrorEnvelope {
  const defaultRetryable =
    code === "PROVIDER_ERROR" ||
    code === "RATE_LIMITED" ||
    code === "UNAVAILABLE";

  return {
    ok: false,
    error: {
      code,
      message,
      retryable: options.retryable ?? defaultRetryable,
    },
    meta: buildMeta(options.meta),
  };
}

export function httpStatusForError(code: ApiErrorCode): number {
  switch (code) {
    case "VALIDATION_ERROR":
      return 400;
    case "UNAUTHORIZED":
      return 401;
    case "NOT_FOUND":
      return 404;
    case "RATE_LIMITED":
      return 429;
    case "NOT_IMPLEMENTED":
      return 501;
    case "PROVIDER_ERROR":
      return 502;
    case "NOT_CONFIGURED":
    case "UNAVAILABLE":
      return 503;
    case "INTERNAL":
    default:
      return 500;
  }
}

export function deriveStep1DataStatus(hasProvider: boolean): DataStatus {
  return hasProvider ? "UNAVAILABLE" : "NOT_CONFIGURED";
}
