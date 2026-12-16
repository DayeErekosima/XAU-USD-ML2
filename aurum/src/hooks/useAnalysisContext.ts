import { useCallback, useEffect, useState } from "react";
import type {
  AnalysisSnapshotPayload,
  ContextStatusPayload,
  EventRiskPayload,
  Horizon,
  IndicatorsLatestPayload,
  MacroContextPayload,
  MtfAnalysisPayload,
  StructurePayload,
  Timeframe,
} from "../../shared/contracts.ts";
import type { OverlayLinePoint } from "../components/CandlestickChart.tsx";
import { apiClient, type ApiCallResult } from "../lib/api.ts";

export type ServiceReadiness = "OK" | "NOT_CONFIGURED" | "UNAVAILABLE";

export interface AnalysisContextState {
  loading: boolean;
  rescanning: boolean;
  mlStatus: ServiceReadiness;
  mlMessage: string | null;
  snapshot: AnalysisSnapshotPayload | null;
  indicatorsLatest: IndicatorsLatestPayload | null;
  mtf: MtfAnalysisPayload | null;
  structure: StructurePayload | null;
  ema9Series: OverlayLinePoint[];
  macro: MacroContextPayload | null;
  eventRisk: EventRiskPayload | null;
  contextStatus: ContextStatusPayload | null;
  lastUpdatedAt: string | null;
  rescan: () => Promise<void>;
}

function classifyMlResult<T>(res: ApiCallResult<T>): {
  status: ServiceReadiness;
  message: string | null;
} {
  if (res.networkError || !res.envelope) {
    return {
      status: "UNAVAILABLE",
      message: res.networkError ?? "Unable to reach gateway analysis proxy.",
    };
  }
  if (res.envelope.ok) {
    return { status: "OK", message: null };
  }
  if (res.envelope.error.code === "NOT_CONFIGURED") {
    return { status: "NOT_CONFIGURED", message: res.envelope.error.message };
  }
  return { status: "UNAVAILABLE", message: res.envelope.error.message };
}

export function useAnalysisContext(opts: {
  baseUrl: string;
  horizon: Horizon;
  chartTimeframe: Timeframe;
  analysisUpdatedSeq: number;
}): AnalysisContextState {
  const { baseUrl, horizon, chartTimeframe, analysisUpdatedSeq } = opts;

  const [loading, setLoading] = useState<boolean>(true);
  const [rescanning, setRescanning] = useState<boolean>(false);
  const [mlStatus, setMlStatus] = useState<ServiceReadiness>("NOT_CONFIGURED");
  const [mlMessage, setMlMessage] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<AnalysisSnapshotPayload | null>(null);
  const [indicatorsLatest, setIndicatorsLatest] =
    useState<IndicatorsLatestPayload | null>(null);
  const [mtf, setMtf] = useState<MtfAnalysisPayload | null>(null);
  const [structure, setStructure] = useState<StructurePayload | null>(null);
  const [ema9Series, setEma9Series] = useState<OverlayLinePoint[]>([]);
  const [macro, setMacro] = useState<MacroContextPayload | null>(null);
  const [eventRisk, setEventRisk] = useState<EventRiskPayload | null>(null);
  const [contextStatus, setContextStatus] =
    useState<ContextStatusPayload | null>(null);
  const [lastUpdatedAt, setLastUpdatedAt] = useState<string | null>(null);

  const fetchAll = useCallback(
    async (isManual: boolean) => {
      if (isManual) setRescanning(true);
      apiClient.setBaseUrl(baseUrl);

      const [
        snapRes,
        indRes,
        mtfRes,
        structRes,
        emaRes,
        macroRes,
        riskRes,
        ctxStatusRes,
      ] = await Promise.all([
        apiClient.getAnalysisSnapshot(horizon),
        apiClient.getIndicatorsLatest(horizon),
        apiClient.getMtfAnalysis(),
        apiClient.getStructure({ timeframe: horizon }),
        apiClient.getIndicatorsSeries({
          timeframe: chartTimeframe,
          names: "ema_9",
          limit: 500,
        }),
        apiClient.getMacroContext(),
        apiClient.getEventRisk(),
        apiClient.getContextStatus(),
      ]);

      const snapState = classifyMlResult(snapRes);
      const indState = classifyMlResult(indRes);

      if (snapRes.envelope?.ok) {
        setSnapshot(snapRes.envelope.data);
      } else {
        setSnapshot(null);
      }

      if (indRes.envelope?.ok) {
        setIndicatorsLatest(indRes.envelope.data);
      } else {
        setIndicatorsLatest(null);
      }

      if (mtfRes.envelope?.ok) {
        setMtf(mtfRes.envelope.data);
      } else {
        setMtf(null);
      }

      if (structRes.envelope?.ok) {
        setStructure(structRes.envelope.data);
      } else {
        setStructure(null);
      }

      if (emaRes.envelope?.ok) {
        const pts: OverlayLinePoint[] = [];
        for (const pt of emaRes.envelope.data.points) {
          const val = pt.values.ema_9;
          if (typeof val === "number" && Number.isFinite(val)) {
            pts.push({ timestamp: pt.timestamp, value: val });
          }
        }
        setEma9Series(pts);
      } else {
        setEma9Series([]);
      }

      if (snapState.status === "OK" || indState.status === "OK") {
        setMlStatus("OK");
        setMlMessage(null);
      } else {
        setMlStatus(snapState.status);
        setMlMessage(snapState.message ?? indState.message);
      }

      if (macroRes.envelope?.ok) {
        setMacro(macroRes.envelope.data);
      }
      if (riskRes.envelope?.ok) {
        setEventRisk(riskRes.envelope.data);
      }
      if (ctxStatusRes.envelope?.ok) {
        setContextStatus(ctxStatusRes.envelope.data);
      }

      setLastUpdatedAt(new Date().toISOString());
      setLoading(false);
      setRescanning(false);
    },
    [baseUrl, horizon, chartTimeframe]
  );

  useEffect(() => {
    void fetchAll(false);
  }, [fetchAll, analysisUpdatedSeq]);

  const rescan = useCallback(async () => {
    await fetchAll(true);
  }, [fetchAll]);

  return {
    loading,
    rescanning,
    mlStatus,
    mlMessage,
    snapshot,
    indicatorsLatest,
    mtf,
    structure,
    ema9Series,
    macro,
    eventRisk,
    contextStatus,
    lastUpdatedAt,
    rescan,
  };
}
