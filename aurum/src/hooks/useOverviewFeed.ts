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

export interface OpenTradeItem {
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
}

export interface PendingLimitItem {
  id: string;
  instrument: string;
  side: "BUY" | "SELL";
  units: number;
  price: number;
  gtd_time: string | null;
}

export interface ExecutionHistoryItem {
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
}

export interface RuleOverview {
  configured: boolean;
  is_demo: boolean;
  enabled: boolean;
  risk_pct: number;
  config_version: number;
  max_open_trades_per_pair: number;
  max_open_trades: number;
  health: {
    account_ok: boolean;
    pricing_ok: boolean;
    positions_ok: boolean;
  };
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
  prices: {
    XAU_USD: InstrumentQuote | null;
    EUR_USD: InstrumentQuote | null;
    GBP_JPY: InstrumentQuote | null;
    USD_JPY: InstrumentQuote | null;
    NAS100_USD: InstrumentQuote | null;
  };
  open_trades: OpenTradeItem[] | null;
  pending_limits: PendingLimitItem[] | null;
  recent_executions: ExecutionHistoryItem[];
}

export interface OverviewFeedState {
  data: RuleOverview | null;
  freshness: Freshness;
  elapsedMs: number;
  consecutiveFailures: number;
  lastError: string | null;
  refreshNow: () => Promise<void>;
}

const POLL_INTERVAL_MS = 10_000;
const REQUEST_TIMEOUT_MS = 8_000;
const STALE_THRESHOLD_MS = 25_000;
const DISCONNECTED_THRESHOLD_MS = 60_000;

export function useOverviewFeed(gatewayBaseUrl: string): OverviewFeedState {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");
  const [data, setData] = useState<RuleOverview | null>(null);
  const [lastPerfMs, setLastPerfMs] = useState<number | null>(null);
  const [lastWallMs, setLastWallMs] = useState<number | null>(null);
  const [consecutiveFailures, setConsecutiveFailures] = useState<number>(0);
  const [lastError, setLastError] = useState<string | null>(null);
  const [tick, setTick] = useState<number>(0);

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
      setLastError("Invalid response from trading server");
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
    setData(payload);
    setLastPerfMs(performance.now());
    setLastWallMs(Date.now());
    setConsecutiveFailures(0);

    // Check server-reported per-dependency health
    const h = payload.health;
    if (payload.configured && h && (!h.account_ok || !h.pricing_ok || !h.positions_ok)) {
      const broken: string[] = [];
      if (!h.account_ok) broken.push("account balance");
      if (!h.pricing_ok) broken.push("live prices");
      if (!h.positions_ok) broken.push("open positions");
      setLastError(`Broker did not return ${broken.join(", ")}`);
    } else {
      setLastError(null);
    }
  }, [apiBase]);

  // 10s poll + immediate refresh on mount & laptop wake / tab focus
  useEffect(() => {
    void pollOverview();
    const pollId = setInterval(() => void pollOverview(), POLL_INTERVAL_MS);
    const onVis = () => {
      if (document.visibilityState === "visible") {
        void pollOverview();
      }
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      clearInterval(pollId);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [pollOverview]);

  // 1s local clock so elapsed age updates smoothly even if network hangs
  useEffect(() => {
    const id = setInterval(() => setTick((t) => t + 1), 1_000);
    return () => clearInterval(id);
  }, []);

  // Sleep-safe monotonic elapsed time:
  // performance.now() ignores backwards NTP jumps; Date.now() catches laptop sleep!
  void tick;
  const elapsedMs =
    lastPerfMs !== null && lastWallMs !== null
      ? Math.max(
          performance.now() - lastPerfMs,
          Math.max(0, Date.now() - lastWallMs)
        )
      : Infinity;

  const depDegraded = Boolean(
    data?.configured &&
      data?.health &&
      (!data.health.account_ok ||
        !data.health.pricing_ok ||
        !data.health.positions_ok)
  );

  let freshness: Freshness;
  if (data === null) {
    freshness = consecutiveFailures === 0 ? "LOADING" : "DISCONNECTED";
  } else if (elapsedMs >= DISCONNECTED_THRESHOLD_MS) {
    freshness = "DISCONNECTED";
  } else if (
    depDegraded ||
    elapsedMs >= STALE_THRESHOLD_MS ||
    consecutiveFailures >= 2
  ) {
    freshness = "STALE";
  } else {
    freshness = "LIVE";
  }

  return {
    data,
    freshness,
    elapsedMs,
    consecutiveFailures,
    lastError,
    refreshNow: pollOverview,
  };
}
