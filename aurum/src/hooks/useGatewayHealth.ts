import { useCallback, useEffect, useState } from "react";
import type {
  ConfigStatus,
  DataStatus,
  HealthPayload,
  MarketPricePayload,
  MarketStatusPayload,
} from "../../shared/contracts.ts";
import { apiClient } from "../lib/api.ts";

const STATUS_POLL_INTERVAL_MS = 20_000;

export interface GatewayState {
  health: HealthPayload | null;
  configStatus: ConfigStatus | null;
  marketStatus: MarketStatusPayload | null;
  marketPrice: MarketPricePayload | null;
  dataStatus: DataStatus;
  loading: boolean;
  refreshing: boolean;
  error: string | null;
  lastCheckedAt: string | null;
  refresh: () => Promise<void>;
}

export function useGatewayHealth(baseUrl: string): GatewayState {
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [configStatus, setConfigStatus] = useState<ConfigStatus | null>(null);
  const [marketStatus, setMarketStatus] = useState<MarketStatusPayload | null>(
    null
  );
  const [marketPrice, setMarketPrice] = useState<MarketPricePayload | null>(
    null
  );
  const [dataStatus, setDataStatus] = useState<DataStatus>("NOT_CONFIGURED");
  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);

  const pollMarketOnly = useCallback(async () => {
    apiClient.setBaseUrl(baseUrl);
    const [statusRes, priceRes] = await Promise.all([
      apiClient.getMarketStatus(),
      apiClient.getMarketPrice(),
    ]);

    if (statusRes.envelope?.ok) {
      setMarketStatus(statusRes.envelope.data);
      setDataStatus(statusRes.envelope.data.data_status);
    }
    if (priceRes.envelope?.ok) {
      setMarketPrice(priceRes.envelope.data);
    }
    setLastCheckedAt(new Date().toISOString());
  }, [baseUrl]);

  const fetchAll = useCallback(
    async (isManual: boolean) => {
      apiClient.setBaseUrl(baseUrl);
      if (isManual) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }
      setError(null);

      const [healthRes, configRes, statusRes, priceRes] = await Promise.all([
        apiClient.getHealth(),
        apiClient.getConfigStatus(),
        apiClient.getMarketStatus(),
        apiClient.getMarketPrice(),
      ]);

      if (healthRes.networkError || !healthRes.envelope) {
        setHealth(null);
        setConfigStatus(null);
        setMarketStatus(null);
        setMarketPrice(null);
        setDataStatus("UNAVAILABLE");
        setError(healthRes.networkError ?? "Failed to read gateway health.");
      } else if (!healthRes.envelope.ok) {
        setHealth(null);
        setDataStatus(healthRes.envelope.meta.data_status);
        setError(healthRes.envelope.error.message);
      } else {
        setHealth(healthRes.envelope.data);
        setDataStatus(healthRes.envelope.meta.data_status);
        if (configRes.envelope?.ok) {
          setConfigStatus(configRes.envelope.data);
        } else {
          setConfigStatus(healthRes.envelope.data.config);
        }
        if (statusRes.envelope?.ok) {
          setMarketStatus(statusRes.envelope.data);
          setDataStatus(statusRes.envelope.data.data_status);
        }
        if (priceRes.envelope?.ok) {
          setMarketPrice(priceRes.envelope.data);
        }
      }

      setLastCheckedAt(new Date().toISOString());
      setLoading(false);
      setRefreshing(false);
    },
    [baseUrl]
  );

  useEffect(() => {
    void fetchAll(false);
    const intervalId = window.setInterval(() => {
      void pollMarketOnly();
    }, STATUS_POLL_INTERVAL_MS);
    return () => window.clearInterval(intervalId);
  }, [fetchAll, pollMarketOnly]);

  const refresh = useCallback(async () => {
    await fetchAll(true);
  }, [fetchAll]);

  return {
    health,
    configStatus,
    marketStatus,
    marketPrice,
    dataStatus,
    loading,
    refreshing,
    error,
    lastCheckedAt,
    refresh,
  };
}
