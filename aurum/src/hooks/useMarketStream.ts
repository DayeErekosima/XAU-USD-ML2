import { useCallback, useEffect, useRef, useState } from "react";
import type {
  DataStatus,
  MarketPricePayload,
  MarketStatusPayload,
  WsAnalysisUpdatedPayload,
  WsCandleClosedPayload,
  WsConnectionState,
  WsHeartbeatPayload,
} from "../../shared/contracts.ts";
import { apiClient } from "../lib/api.ts";
import {
  buildWsUrl,
  computeReconnectDelayMs,
  KNOWN_WS_TYPES,
  parseWsEnvelope,
  POLLING_FALLBACK_INTERVAL_MS,
  shouldEnterPollingFallback,
} from "../lib/wsReconnect.ts";

export interface MarketStreamState {
  connectionState: WsConnectionState;
  price: MarketPricePayload | null;
  status: MarketStatusPayload | null;
  dataStatus: DataStatus;
  lastClosedCandle: WsCandleClosedPayload | null;
  closedCandleSeq: number;
  analysisUpdatedSeq: number;
  lastAnalysisAsOf: string | null;
  resyncCounter: number;
  clockOffsetMs: number;
  lastMessageAt: string | null;
  forceResync: () => Promise<void>;
}

export function useMarketStream(baseUrl: string): MarketStreamState {
  const [connectionState, setConnectionState] = useState<WsConnectionState>(
    typeof navigator !== "undefined" && navigator.onLine === false
      ? "OFFLINE"
      : "RECONNECTING"
  );
  const [price, setPrice] = useState<MarketPricePayload | null>(null);
  const [status, setStatus] = useState<MarketStatusPayload | null>(null);
  const [dataStatus, setDataStatus] = useState<DataStatus>("NOT_CONFIGURED");
  const [lastClosedCandle, setLastClosedCandle] =
    useState<WsCandleClosedPayload | null>(null);
  const [closedCandleSeq, setClosedCandleSeq] = useState<number>(0);
  const [analysisUpdatedSeq, setAnalysisUpdatedSeq] = useState<number>(0);
  const [lastAnalysisAsOf, setLastAnalysisAsOf] = useState<string | null>(null);
  const [resyncCounter, setResyncCounter] = useState<number>(0);
  const [clockOffsetMs, setClockOffsetMs] = useState<number>(0);
  const [lastMessageAt, setLastMessageAt] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const pollingTimerRef = useRef<number | null>(null);
  const failuresRef = useRef<number>(0);
  const hasConnectedOnceRef = useRef<boolean>(false);
  const lastCandleTsRef = useRef<string | null>(null);
  const disposedRef = useRef<boolean>(false);

  const calibrateClock = useCallback((serverIso: string) => {
    const serverMs = new Date(serverIso).getTime();
    if (!Number.isNaN(serverMs)) {
      setClockOffsetMs(serverMs - Date.now());
    }
  }, []);

  const performRestSync = useCallback(async () => {
    apiClient.setBaseUrl(baseUrl);
    const [statusRes, priceRes] = await Promise.all([
      apiClient.getMarketStatus(),
      apiClient.getMarketPrice(),
    ]);

    if (disposedRef.current) return;

    if (statusRes.envelope?.ok) {
      setStatus(statusRes.envelope.data);
      setDataStatus(statusRes.envelope.data.data_status);
      calibrateClock(statusRes.envelope.data.server_time);
      if (statusRes.envelope.data.candles_15m.latest) {
        lastCandleTsRef.current = statusRes.envelope.data.candles_15m.latest;
      }
    }

    if (priceRes.envelope?.ok) {
      setPrice(priceRes.envelope.data);
      setDataStatus(priceRes.envelope.meta.data_status);
      calibrateClock(priceRes.envelope.meta.generated_at);
    }

    setLastMessageAt(new Date().toISOString());
  }, [baseUrl, calibrateClock]);

  const stopPollingFallback = useCallback(() => {
    if (pollingTimerRef.current !== null) {
      window.clearInterval(pollingTimerRef.current);
      pollingTimerRef.current = null;
    }
  }, []);

  const startPollingFallback = useCallback(() => {
    if (pollingTimerRef.current !== null) return;
    void performRestSync();
    pollingTimerRef.current = window.setInterval(() => {
      if (typeof navigator !== "undefined" && navigator.onLine === false) {
        setConnectionState("OFFLINE");
        return;
      }
      void performRestSync();
    }, POLLING_FALLBACK_INTERVAL_MS);
  }, [performRestSync]);

  useEffect(() => {
    disposedRef.current = false;
    failuresRef.current = 0;
    hasConnectedOnceRef.current = false;

    const clearReconnectTimer = () => {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
    };

    const connect = () => {
      if (disposedRef.current) return;
      if (typeof navigator !== "undefined" && navigator.onLine === false) {
        setConnectionState("OFFLINE");
        return;
      }

      clearReconnectTimer();
      let wsUrl: string;
      try {
        wsUrl = buildWsUrl(baseUrl, window.location.origin);
      } catch {
        setConnectionState("POLLING_FALLBACK");
        startPollingFallback();
        return;
      }

      let socket: WebSocket;
      try {
        socket = new WebSocket(wsUrl);
      } catch {
        failuresRef.current += 1;
        if (shouldEnterPollingFallback(failuresRef.current)) {
          setConnectionState("POLLING_FALLBACK");
          startPollingFallback();
        }
        return;
      }

      wsRef.current = socket;
      let opened = false;

      socket.onopen = () => {
        if (disposedRef.current) {
          socket.close();
          return;
        }
        opened = true;
        const isReconnect = hasConnectedOnceRef.current;
        hasConnectedOnceRef.current = true;
        failuresRef.current = 0;
        stopPollingFallback();
        setConnectionState("CONNECTED");

        if (isReconnect) {
          // Request missed completed candles + fresh snapshot on reconnect
          try {
            socket.send(
              JSON.stringify({
                type: "resync",
                since:
                  lastCandleTsRef.current ??
                  new Date(Date.now() - 2 * 60 * 60 * 1000).toISOString(),
              })
            );
          } catch {
            // ignore send failure
          }
          setResyncCounter((c) => c + 1);
          void performRestSync();
        }
      };

      socket.onmessage = (event) => {
        if (disposedRef.current || typeof event.data !== "string") return;
        const envelope = parseWsEnvelope(event.data);
        if (!envelope) return;

        calibrateClock(envelope.ts);
        setLastMessageAt(new Date().toISOString());

        // Strictly ignore unknown message types per WS contract
        if (!KNOWN_WS_TYPES.has(envelope.type)) {
          return;
        }

        if (envelope.type === "price" && envelope.data) {
          const payload = envelope.data as MarketPricePayload;
          setPrice(payload);
          return;
        }

        if (envelope.type === "status" && envelope.data) {
          const payload = envelope.data as MarketStatusPayload;
          setStatus(payload);
          setDataStatus(payload.data_status);
          if (payload.candles_15m.latest) {
            lastCandleTsRef.current = payload.candles_15m.latest;
          }
          return;
        }

        if (envelope.type === "candle_closed" && envelope.data) {
          const payload = envelope.data as WsCandleClosedPayload;
          if (payload.candle?.timestamp) {
            lastCandleTsRef.current = payload.candle.timestamp;
            setLastClosedCandle(payload);
            setClosedCandleSeq((seq) => seq + 1);
          }
          return;
        }

        if (envelope.type === "analysis_updated" && envelope.data) {
          const payload = envelope.data as WsAnalysisUpdatedPayload;
          if (payload.as_of_candle) {
            setLastAnalysisAsOf(payload.as_of_candle);
          }
          setAnalysisUpdatedSeq((seq) => seq + 1);
          return;
        }

        if (envelope.type === "heartbeat" && envelope.data) {
          const hb = envelope.data as WsHeartbeatPayload;
          if (hb.server_time) {
            calibrateClock(hb.server_time);
          }
        }
      };

      socket.onerror = () => {
        // Error always triggers onclose next
      };

      socket.onclose = () => {
        if (disposedRef.current) return;
        wsRef.current = null;

        if (!opened) {
          failuresRef.current += 1;
        } else {
          failuresRef.current = 1;
        }

        if (typeof navigator !== "undefined" && navigator.onLine === false) {
          setConnectionState("OFFLINE");
          return;
        }

        if (shouldEnterPollingFallback(failuresRef.current)) {
          setConnectionState("POLLING_FALLBACK");
          startPollingFallback();
        } else {
          setConnectionState("RECONNECTING");
        }

        const delayMs = computeReconnectDelayMs(failuresRef.current - 1);
        reconnectTimerRef.current = window.setTimeout(() => {
          connect();
        }, delayMs);
      };
    };

    const handleOnline = () => {
      failuresRef.current = 0;
      setConnectionState("RECONNECTING");
      connect();
    };

    const handleOffline = () => {
      clearReconnectTimer();
      stopPollingFallback();
      setConnectionState("OFFLINE");
    };

    window.addEventListener("online", handleOnline);
    window.addEventListener("offline", handleOffline);

    // Hydrate via REST immediately while WS handshake initializes
    void performRestSync();
    connect();

    return () => {
      disposedRef.current = true;
      window.removeEventListener("online", handleOnline);
      window.removeEventListener("offline", handleOffline);
      clearReconnectTimer();
      stopPollingFallback();
      if (wsRef.current) {
        try {
          wsRef.current.close(1000, "Component unmounted");
        } catch {
          // ignore
        }
        wsRef.current = null;
      }
    };
  }, [
    baseUrl,
    calibrateClock,
    performRestSync,
    startPollingFallback,
    stopPollingFallback,
  ]);

  const forceResync = useCallback(async () => {
    setResyncCounter((c) => c + 1);
    await performRestSync();
  }, [performRestSync]);

  return {
    connectionState,
    price,
    status,
    dataStatus,
    lastClosedCandle,
    closedCandleSeq,
    analysisUpdatedSeq,
    lastAnalysisAsOf,
    resyncCounter,
    clockOffsetMs,
    lastMessageAt,
    forceResync,
  };
}
