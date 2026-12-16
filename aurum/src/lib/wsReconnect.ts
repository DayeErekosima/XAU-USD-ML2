import type { WsMessage } from "../../shared/contracts.ts";

export const WS_POLLING_FALLBACK_THRESHOLD = 3;
export const WS_MIN_RECONNECT_MS = 1_000;
export const WS_MAX_RECONNECT_MS = 30_000;
export const POLLING_FALLBACK_INTERVAL_MS = 10_000;

/**
 * Derives the WebSocket `/ws` endpoint from the configured Gateway HTTP base URL
 * or the browser's current origin in same-origin mode.
 */
export function buildWsUrl(baseUrl: string, currentOrigin?: string): string {
  const trimmed = baseUrl.trim().replace(/\/+$/, "");
  if (trimmed.length > 0) {
    const parsed = new URL(trimmed);
    const protocol = parsed.protocol === "https:" ? "wss:" : "ws:";
    const basePath = parsed.pathname.replace(/\/+$/, "");
    return `${protocol}//${parsed.host}${basePath}/ws`;
  }

  const origin =
    currentOrigin ??
    (typeof window !== "undefined" ? window.location.origin : "http://localhost:3000");
  const parsed = new URL(origin);
  const protocol = parsed.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${parsed.host}/ws`;
}

/**
 * Deterministic exponential backoff (1s -> 2s -> 4s -> 8s -> 16s -> 30s)
 * with bounded deterministic spread (0..499ms) — strictly non-random.
 */
export function computeReconnectDelayMs(attempt: number): number {
  const safeAttempt = Math.max(0, Math.floor(attempt));
  const base = Math.min(
    WS_MAX_RECONNECT_MS,
    WS_MIN_RECONNECT_MS * Math.pow(2, Math.min(safeAttempt, 6))
  );
  const deterministicOffset = ((safeAttempt + 1) * 373) % 500;
  return Math.min(WS_MAX_RECONNECT_MS, base + deterministicOffset);
}

/**
 * Switches the client into 10s REST polling fallback after 3 consecutive WS failures.
 */
export function shouldEnterPollingFallback(consecutiveFailures: number): boolean {
  return consecutiveFailures >= WS_POLLING_FALLBACK_THRESHOLD;
}

/**
 * Safely parses a gateway WebSocket `{ type, ts, data }` message.
 * Returns null for invalid JSON or malformed envelopes without throwing.
 */
export function parseWsEnvelope(raw: string): WsMessage<unknown> | null {
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return null;
    }
    const record = parsed as Record<string, unknown>;
    if (typeof record.type !== "string" || typeof record.ts !== "string") {
      return null;
    }
    return {
      type: record.type,
      ts: record.ts,
      data: record.data,
    };
  } catch {
    return null;
  }
}

/**
 * Known gateway WebSocket message types handled in Steps 3-9.
 * Any other type MUST be ignored gracefully per the WS contract.
 */
export const KNOWN_WS_TYPES = new Set([
  "price",
  "candle_closed",
  "status",
  "heartbeat",
  "analysis_updated",
]);
