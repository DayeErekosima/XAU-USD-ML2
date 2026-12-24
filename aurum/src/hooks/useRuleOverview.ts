import { useCallback, useEffect, useRef, useState } from "react";

export type Freshness = "LOADING" | "LIVE" | "STALE" | "DISCONNECTED";

export interface InstrumentQuote {
  bid: number;
  ask: number;
  spread?: number;
  spreadPips?: number;
  tradeable: boolean;
  tick_age_ms: number | null;
}

export interface DependencyHealth {
  account_ok: boolean;
  pricing_ok: boolean;
  positions_ok: boolean;
}

export interface RuleOverview {
  configured: boolean;
  is_demo: boolean;
  enabled: boolean;
  risk_pct: number;
  config_version: number;
  max_open_trades_per_pair: number;
  health: DependencyHealth;
  account: {
    accountId: string;
    currency: string;
    balance: number;
    nav: number;
    unrealizedPl: number;
    marginAvailable: number;
  } | null;
  money_at_risk_account_ccy: number | null;
  money_at_risk_pct: number | null;
  prices: Record<string, InstrumentQuote | null>;
  open_trades: Array<{
    id: string;
    instrument: string;
    side: "BUY" | "SELL";
    units: number;
    entry_price: number;
    stop_loss: number | null;
    take_profit: number | null;
    unrealized_pl: number;
    open_time: string;
    system: string;
    partial_tp_r: number | null;
  }> | null;
  pending_limits: Array<{
    id: string;
    instrument: string;
    side: "BUY" | "SELL";
    units: number;
    price: number;
    gtd_time: string | null;
  }> | null;
  recent_executions: Array<{
    id: string;
    symbol?: string;
    direction: "BUY" | "SELL";
    units: number;
    entry_price: number;
    stop_loss: number;
    take_profit: number;
    risk_pct: number;
    status: string;
    reason: string;
    created_at: string;
  }>;
}

export const POLL_INTERVAL_MS = 10_000;
export const REQUEST_TIMEOUT_MS = 8_000;
export const STALE_THRESHOLD_MS = 25_000;
export const DISCONNECTED_THRESHOLD_MS = 60_000;

export interface DeriveFreshnessInput {
  data: RuleOverview | null;
  lastPerfMs: number | null;
  lastWallMs: number | null;
  nowPerfMs: number;
  nowWallMs: number;
  consecutiveFailures: number;
}

/**
 * Sleep-safe monotonic elapsed time.
 * - performance.now() is monotonic (immune to backwards NTP jumps).
 * - Date.now() catches laptop sleep where performance.now() pauses.
 */
export function computeElapsedMs(
  lastPerfMs: number | null,
  lastWallMs: number | null,
  nowPerfMs: number,
  nowWallMs: number
): number {
  if (lastPerfMs === null || lastWallMs === null) return Infinity;
  const perfDiff = Math.max(0, nowPerfMs - lastPerfMs);
  const wallDiff = Math.max(0, nowWallMs - lastWallMs);
  return Math.max(perfDiff, wallDiff);
}

/**
 * Computes the worst quote age ONLY across currently tradeable (open) markets.
 * - Closed markets (tradeable === false) are ignored so weekends/holidays never trigger STALE.
 * - Returns null if all markets are currently closed.
 * - Returns Infinity if an open market has a missing tick_age_ms.
 */
export function maxOpenMarketQuoteAgeMs(
  prices: Record<string, InstrumentQuote | null>
): number | null {
  let maxAge: number | null = null;
  for (const quote of Object.values(prices)) {
    if (!quote || !quote.tradeable) continue;
    if (quote.tick_age_ms === null || !Number.isFinite(quote.tick_age_ms)) {
      return Infinity;
    }
    maxAge = maxAge === null ? quote.tick_age_ms : Math.max(maxAge, quote.tick_age_ms);
  }
  return maxAge;
}

/**
 * Pure freshness classifier — no React state, no side effects, directly unit-testable.
 */
export function deriveFreshness(input: DeriveFreshnessInput): Freshness {
  const { data, lastPerfMs, lastWallMs, nowPerfMs, nowWallMs, consecutiveFailures } = input;

  if (data === null) {
    return consecutiveFailures === 0 ? "LOADING" : "DISCONNECTED";
  }

  const clientElapsedMs = computeElapsedMs(lastPerfMs, lastWallMs, nowPerfMs, nowWallMs);
  if (clientElapsedMs >= DISCONNECTED_THRESHOLD_MS) {
    return "DISCONNECTED";
  }

  // Fail-closed: missing health object or any false dependency -> STALE ("I don't know" != LIVE)
  const h = data.health;
  if (!h || (data.configured && (!h.account_ok || !h.pricing_ok || !h.positions_ok))) {
    return "STALE";
  }

  // Fail-closed: empty prices map or every quote null -> STALE
  const quotes = data.prices
    ? Object.values(data.prices).filter((q): q is InstrumentQuote => q !== null)
    : [];
  if (data.configured && quotes.length === 0) {
    return "STALE";
  }

  // Only flag global STALE if EVERY tradeable market is missing tick_age_ms or frozen >= 60s
  // (a single quiet pair stays per-row instead of dimming the entire trading screen!)
  const openQuotes = quotes.filter((q) => q.tradeable);
  if (openQuotes.length > 0) {
    const allOpenQuotesFrozen = openQuotes.every(
      (q) =>
        q.tick_age_ms === null ||
        !Number.isFinite(q.tick_age_ms) ||
        q.tick_age_ms >= DISCONNECTED_THRESHOLD_MS
    );
    if (allOpenQuotesFrozen) {
      return "STALE";
    }
  }

  if (clientElapsedMs >= STALE_THRESHOLD_MS || consecutiveFailures >= 2) {
    return "STALE";
  }

  return "LIVE";
}

export interface RuleOverviewHookResult {
  data: RuleOverview | null;
  freshness: Freshness;
  elapsedMs: number;
  consecutiveFailures: number;
  lastError: string | null;
  pollOverview: () => Promise<void>;
}

export function useRuleOverview(gatewayBaseUrl: string): RuleOverviewHookResult {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");

  const [data, setData] = useState<RuleOverview | null>(null);
  const [lastPerfMs, setLastPerfMs] = useState<number | null>(null);
  const [lastWallMs, setLastWallMs] = useState<number | null>(null);
  const [consecutiveFailures, setConsecutiveFailures] = useState<number>(0);
  const [lastError, setLastError] = useState<string | null>(null);
  const [, setTick] = useState<number>(0);

  const latestReqId = useRef<number>(0);

  const pollOverview = useCallback(async () => {
    const reqId = ++latestReqId.current;

    let res: Response;
    try {
      res = await fetch(`${apiBase}/api/execution/rule-overview`, {
        signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
      });
    } catch (err) {
      if (reqId !== latestReqId.current) return;
      const isTimeout =
        err instanceof Error &&
        (err.name === "TimeoutError" || err.name === "AbortError");
      setConsecutiveFailures((n) => n + 1);
      setLastError(
        isTimeout ? "Request timed out (8s)" : "Cannot reach trading server"
      );
      return;
    }

    if (reqId !== latestReqId.current) return;

    if (!res.ok) {
      setConsecutiveFailures((n) => n + 1);
      setLastError(`Server returned HTTP ${res.status}`);
      return;
    }

    let json: any;
    try {
      json = await res.json();
    } catch {
      if (reqId !== latestReqId.current) return;
      setConsecutiveFailures((n) => n + 1);
      setLastError("Malformed JSON from trading server");
      return;
    }

    if (reqId !== latestReqId.current) return;

    if (json?.ok !== true || !json?.data) {
      setConsecutiveFailures((n) => n + 1);
      setLastError(
        String(json?.error?.message || "Trading server returned an error")
      );
      return;
    }

    const payload = json.data as RuleOverview;
    // Preserve last known open_trades / pending_limits / account if a partial broker failure returns null
    setData((prev) => {
      if (!prev) return payload;
      return {
        ...payload,
        account: payload.account ?? prev.account,
        open_trades: payload.open_trades !== null ? payload.open_trades : prev.open_trades,
        pending_limits: payload.pending_limits !== null ? payload.pending_limits : prev.pending_limits,
      };
    });
    setLastPerfMs(performance.now());
    setLastWallMs(Date.now());
    setConsecutiveFailures(0);

    const h = payload.health;
    if (payload.configured && h && (!h.account_ok || !h.pricing_ok || !h.positions_ok)) {
      const missing: string[] = [];
      if (!h.account_ok) missing.push("account balance");
      if (!h.pricing_ok) missing.push("prices");
      if (!h.positions_ok) missing.push("open positions");
      setLastError(`Broker did not return ${missing.join(", ")}`);
    } else {
      setLastError(null);
    }
  }, [apiBase]);

  useEffect(() => {
    void pollOverview();
    const pollId = setInterval(() => void pollOverview(), POLL_INTERVAL_MS);
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void pollOverview();
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      clearInterval(pollId);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [pollOverview]);

  useEffect(() => {
    const clockId = setInterval(() => setTick((t) => t + 1), 1_000);
    return () => clearInterval(clockId);
  }, []);

  // Real-time sub-second OANDA ticks for all 5 markets over WebSocket (/ws)
  useEffect(() => {
    if (typeof window === "undefined" || typeof WebSocket === "undefined") return;
    let ws: WebSocket | null = null;
    let closed = false;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (closed) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      try {
        ws = new WebSocket(`${proto}//${window.location.host}/ws`);
      } catch {
        retryTimer = setTimeout(connect, 3_000);
        return;
      }
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(String(ev.data));
          if (msg?.type !== "multi_price" || !msg.data) return;
          const t = msg.data as {
            instrument?: string;
            bid?: number;
            ask?: number;
            tradeable?: boolean;
          };
          const inst = t.instrument;
          const bid = Number(t.bid);
          const ask = Number(t.ask);
          if (!inst || !(bid > 0 && ask > 0)) return;
          setData((prev) => {
            if (!prev || !prev.prices) return prev;
            const tradeable = t.tradeable !== false;
            const nextQuote: InstrumentQuote =
              inst === "XAU_USD"
                ? { bid, ask, spread: Math.round((ask - bid) * 100) / 100, tradeable, tick_age_ms: 0 }
                : inst === "EUR_USD"
                  ? { bid, ask, spreadPips: Math.round((ask - bid) * 100_000) / 10, tradeable, tick_age_ms: 0 }
                  : inst === "GBP_JPY" || inst === "USD_JPY"
                    ? { bid, ask, spreadPips: Math.round((ask - bid) * 1_000) / 10, tradeable, tick_age_ms: 0 }
                    : { bid, ask, spread: Math.round((ask - bid) * 10) / 10, tradeable, tick_age_ms: 0 };
            return {
              ...prev,
              prices: {
                ...prev.prices,
                [inst]: nextQuote,
              },
            };
          });
        } catch {
          // ignore malformed ws frame
        }
      };
      ws.onclose = () => {
        if (!closed) retryTimer = setTimeout(connect, 2_000);
      };
      ws.onerror = () => {
        try { ws?.close(); } catch { /* noop */ }
      };
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      try { ws?.close(); } catch { /* noop */ }
    };
  }, []);

  const nowPerfMs = performance.now();
  const nowWallMs = Date.now();
  const elapsedMs = computeElapsedMs(lastPerfMs, lastWallMs, nowPerfMs, nowWallMs);
  const freshness = deriveFreshness({
    data,
    lastPerfMs,
    lastWallMs,
    nowPerfMs,
    nowWallMs,
    consecutiveFailures,
  });

  return {
    data,
    freshness,
    elapsedMs,
    consecutiveFailures,
    lastError,
    pollOverview,
  };
}
