import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import { RefreshCw } from "lucide-react";
import {
  AreaSeries,
  CandlestickSeries,
  ColorType,
  createChart,
  createSeriesMarkers,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  LineStyle,
  type AreaData,
  type CandlestickData,
  type CreatePriceLineOptions,
  type HistogramData,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type LineData,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import type {
  AggregatedCandle,
  DataStatus,
  ForecastOverlay,
  FormingCandleSnapshot,
  MarketPricePayload,
  Timeframe,
  WsCandleClosedPayload,
} from "../../shared/contracts.ts";
import { apiClient } from "../lib/api.ts";

export interface OverlayLinePoint {
  timestamp: string;
  value: number;
}

export interface OverlayLineOptions {
  color?: string;
  lineWidth?: 1 | 2 | 3 | 4;
  lineStyle?: LineStyle;
  title?: string;
}

/**
 * Typed overlay API exposed for Steps 6 (EMA 9 / indicators), 8 (market structure),
 * and 14 (dual-horizon forecast targets/stop levels & purple ML path cone).
 */
export interface CandlestickChartHandle {
  addPriceLine: (id: string, options: CreatePriceLineOptions) => void;
  removePriceLine: (id: string) => void;
  setMarkers: (markers: SeriesMarker<Time>[]) => void;
  setOverlaySeries: (
    id: string,
    points: OverlayLinePoint[],
    options?: OverlayLineOptions
  ) => void;
  removeOverlaySeries: (id: string) => void;
  scrollToTimestamp: (iso: string) => void;
}

export interface CandlestickChartProps {
  baseUrl: string;
  formingCandle: FormingCandleSnapshot | null;
  lastClosedCandle: WsCandleClosedPayload | null;
  closedCandleSeq: number;
  resyncCounter: number;
  /** Optional controlled timeframe (defaults to internal 15min state). */
  timeframe?: Timeframe;
  onTimeframeChange?: (tf: Timeframe) => void;
  /** Optional live quote for the integrated Chart Header Bar. */
  price?: MarketPricePayload | null;
  dataStatus?: DataStatus;
  /** Real EMA 9 series from ml-service (never fabricated). */
  ema9Points?: OverlayLinePoint[];
  /** Strictly null until Step 14 trains and registers live ML models. */
  forecastOverlay?: ForecastOverlay | null;
  /** Optional timestamp to focus (e.g. when clicking a pattern on Technical Analysis). */
  focusTimestamp?: string | null;
  onRescan?: () => void;
  rescanning?: boolean;
  onOpenSettings?: () => void;
}

interface LegendBar {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number | null;
  volumeType: "tick" | "real" | "none";
  spreadClose: number | null;
  isForming?: boolean;
}

const TIMEFRAMES: Array<{ id: Timeframe; label: string }> = [
  { id: "15min", label: "15m" },
  { id: "1h", label: "1H" },
  { id: "4h", label: "4H" },
  { id: "1d", label: "1D" },
];

const FORECAST_LINE_IDS = ["__aurum_tp", "__aurum_sl", "__aurum_current"] as const;

function isoToUtcSeconds(iso: string): UTCTimestamp {
  return Math.floor(new Date(iso).getTime() / 1000) as UTCTimestamp;
}

function formatAxisTime(sec: number, tzMode: "UTC" | "LOCAL"): string {
  const d = new Date(sec * 1000);
  if (tzMode === "UTC") {
    const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(d.getUTCDate()).padStart(2, "0");
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mi = String(d.getUTCMinutes()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}`;
  }
  return d.toLocaleString([], {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function formatLegendTime(iso: string, tzMode: "UTC" | "LOCAL"): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  if (tzMode === "UTC") {
    return `${d.toISOString().replace("T", " ").slice(0, 16)} UTC`;
  }
  return `${d.toLocaleString([], {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  })} Local`;
}

function toCandlestickPoint(c: {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
}): CandlestickData<Time> {
  return {
    time: isoToUtcSeconds(c.timestamp),
    open: c.open,
    high: c.high,
    low: c.low,
    close: c.close,
  };
}

export const CandlestickChart = forwardRef<
  CandlestickChartHandle,
  CandlestickChartProps
>(function CandlestickChart(
  {
    baseUrl,
    formingCandle,
    lastClosedCandle,
    closedCandleSeq,
    resyncCounter,
    timeframe: controlledTimeframe,
    onTimeframeChange,
    price,
    ema9Points,
    forecastOverlay = null,
    focusTimestamp = null,
    onRescan,
    rescanning = false,
    onOpenSettings,
  },
  ref
) {
  const [internalTimeframe, setInternalTimeframe] =
    useState<Timeframe>("15min");
  const timeframe = controlledTimeframe ?? internalTimeframe;

  const setTimeframe = useCallback(
    (next: Timeframe) => {
      if (controlledTimeframe === undefined) {
        setInternalTimeframe(next);
      }
      onTimeframeChange?.(next);
    },
    [controlledTimeframe, onTimeframeChange]
  );

  const [tzMode, setTzMode] = useState<"UTC" | "LOCAL">("UTC");
  const [loading, setLoading] = useState<boolean>(true);
  const [loadingMore, setLoadingMore] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [barCount, setBarCount] = useState<number>(0);
  const [hasTickVolume, setHasTickVolume] = useState<boolean>(false);
  const [legend, setLegend] = useState<LegendBar | null>(null);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleSeriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeSeriesRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const ema9SeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const forecastPathSeriesRef = useRef<ISeriesApi<"Line"> | null>(null);
  const forecastUpperBandRef = useRef<ISeriesApi<"Area"> | null>(null);
  const forecastLowerLineRef = useRef<ISeriesApi<"Line"> | null>(null);
  const forecastMarkersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const markersPluginRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);
  const priceLinesRef = useRef<Map<string, IPriceLine>>(new Map());
  const overlaySeriesRef = useRef<Map<string, ISeriesApi<"Line">>>(new Map());
  const historyPredSeriesRef = useRef<ISeriesApi<"Line">[]>([]);

  const barsMapRef = useRef<Map<number, AggregatedCandle>>(new Map());
  const latestBarTimeSecRef = useRef<number | null>(null);
  const earliestIsoRef = useRef<string | null>(null);
  const exhaustedHistoryRef = useRef<boolean>(false);
  const fetchingOlderRef = useRef<boolean>(false);
  const timeframeRef = useRef<Timeframe>(timeframe);
  const tzModeRef = useRef<"UTC" | "LOCAL">(tzMode);
  const latestLegendRef = useRef<LegendBar | null>(null);

  timeframeRef.current = timeframe;
  tzModeRef.current = tzMode;

  const focusChartAtTimestamp = useCallback((iso: string) => {
    const chart = chartRef.current;
    if (!chart) return;
    const sec = Number(isoToUtcSeconds(iso));
    if (!Number.isFinite(sec)) return;
    const span =
      timeframeRef.current === "1d"
        ? 45 * 86_400
        : timeframeRef.current === "4h"
          ? 14 * 86_400
          : timeframeRef.current === "1h"
            ? 3 * 86_400
            : 24 * 3_600;
    try {
      chart.timeScale().setVisibleRange({
        from: (sec - span / 2) as UTCTimestamp,
        to: (sec + span / 2) as UTCTimestamp,
      });
    } catch {
      // Non-fatal if timestamp is outside currently loaded range
    }
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      addPriceLine(id, options) {
        const series = candleSeriesRef.current;
        if (!series) return;
        const existing = priceLinesRef.current.get(id);
        if (existing) {
          series.removePriceLine(existing);
        }
        const created = series.createPriceLine(options);
        priceLinesRef.current.set(id, created);
      },
      removePriceLine(id) {
        const series = candleSeriesRef.current;
        const existing = priceLinesRef.current.get(id);
        if (series && existing) {
          series.removePriceLine(existing);
          priceLinesRef.current.delete(id);
        }
      },
      setMarkers(markers) {
        markersPluginRef.current?.setMarkers(markers);
      },
      setOverlaySeries(id, points, options) {
        const chart = chartRef.current;
        if (!chart) return;
        let lineSeries = overlaySeriesRef.current.get(id);
        if (!lineSeries) {
          lineSeries = chart.addSeries(LineSeries, {
            color: options?.color ?? "#D4AF37",
            lineWidth: options?.lineWidth ?? 2,
            lineStyle: options?.lineStyle ?? LineStyle.Solid,
            title: options?.title,
            priceLineVisible: false,
            lastValueVisible: false,
          });
          overlaySeriesRef.current.set(id, lineSeries);
        }
        const sorted: LineData<Time>[] = [...points]
          .sort((a, b) => a.timestamp.localeCompare(b.timestamp))
          .map((p) => ({
            time: isoToUtcSeconds(p.timestamp),
            value: p.value,
          }));
        lineSeries.setData(sorted);
      },
      removeOverlaySeries(id) {
        const chart = chartRef.current;
        const existing = overlaySeriesRef.current.get(id);
        if (chart && existing) {
          chart.removeSeries(existing);
          overlaySeriesRef.current.delete(id);
        }
      },
      scrollToTimestamp(iso) {
        focusChartAtTimestamp(iso);
      },
    }),
    [focusChartAtTimestamp]
  );

  const renderAllBarsToChart = useCallback(
    (bars: AggregatedCandle[], forming: FormingCandleSnapshot | null) => {
      const candleSeries = candleSeriesRef.current;
      const volumeSeries = volumeSeriesRef.current;
      if (!candleSeries || !volumeSeries) return;

      const sorted = [...bars].sort((a, b) =>
        a.timestamp.localeCompare(b.timestamp)
      );

      const map = new Map<number, AggregatedCandle>();
      const candleData: CandlestickData<Time>[] = [];
      const volumeData: HistogramData<Time>[] = [];
      let tickVolFound = false;

      for (const bar of sorted) {
        const sec = Number(isoToUtcSeconds(bar.timestamp));
        map.set(sec, bar);
        candleData.push(toCandlestickPoint(bar));
        if (bar.volume_type === "tick" && bar.volume !== null) {
          tickVolFound = true;
          volumeData.push({
            time: sec as UTCTimestamp,
            value: bar.volume,
            color:
              bar.close >= bar.open
                ? "rgba(0, 192, 135, 0.35)"
                : "rgba(246, 70, 93, 0.35)",
          });
        }
      }

      if (timeframeRef.current === "15min" && forming) {
        const fSec = Number(isoToUtcSeconds(forming.timestamp));
        if (!map.has(fSec)) {
          candleData.push(toCandlestickPoint(forming));
          if (forming.volume !== null) {
            tickVolFound = true;
            volumeData.push({
              time: fSec as UTCTimestamp,
              value: forming.volume,
              color:
                forming.close >= forming.open
                  ? "rgba(212, 175, 55, 0.35)"
                  : "rgba(246, 70, 93, 0.35)",
            });
          }
        }
      }

      barsMapRef.current = map;
      earliestIsoRef.current = sorted[0]?.timestamp ?? null;
      const lastPoint = candleData[candleData.length - 1];
      latestBarTimeSecRef.current =
        lastPoint && typeof lastPoint.time === "number" ? lastPoint.time : null;
      setBarCount(candleData.length);
      setHasTickVolume(tickVolFound);

      candleSeries.setData(candleData);
      volumeSeries.setData(tickVolFound ? volumeData : []);

      const latestBar = sorted[sorted.length - 1];
      if (timeframeRef.current === "15min" && forming) {
        const lg: LegendBar = {
          timestamp: forming.timestamp,
          open: forming.open,
          high: forming.high,
          low: forming.low,
          close: forming.close,
          volume: forming.volume,
          volumeType: forming.volume !== null ? "tick" : "none",
          spreadClose: null,
          isForming: true,
        };
        latestLegendRef.current = lg;
        setLegend(lg);
      } else if (latestBar) {
        const lg: LegendBar = {
          timestamp: latestBar.timestamp,
          open: latestBar.open,
          high: latestBar.high,
          low: latestBar.low,
          close: latestBar.close,
          volume: latestBar.volume,
          volumeType: latestBar.volume_type,
          spreadClose: latestBar.spread_close,
        };
        latestLegendRef.current = lg;
        setLegend(lg);
      } else {
        latestLegendRef.current = null;
        setLegend(null);
      }
    },
    []
  );

  const fetchCandles = useCallback(
    async (tf: Timeframe) => {
      setLoading(true);
      setError(null);
      exhaustedHistoryRef.current = false;
      apiClient.setBaseUrl(baseUrl);

      const res = await apiClient.getMarketCandles({
        timeframe: tf,
        limit: 500,
        includeForming: tf === "15min",
      });

      if (res.networkError || !res.envelope) {
        setError(res.networkError ?? "Failed to load candlestick history.");
        setLoading(false);
        return;
      }

      if (!res.envelope.ok) {
        setError(res.envelope.error.message);
        setLoading(false);
        return;
      }

      renderAllBarsToChart(
        res.envelope.data.candles,
        res.envelope.data.forming_candle
      );
      chartRef.current?.timeScale().fitContent();
      setLoading(false);
    },
    [baseUrl, renderAllBarsToChart]
  );

  const loadOlderHistory = useCallback(async () => {
    if (
      fetchingOlderRef.current ||
      exhaustedHistoryRef.current ||
      !earliestIsoRef.current
    ) {
      return;
    }

    fetchingOlderRef.current = true;
    setLoadingMore(true);
    apiClient.setBaseUrl(baseUrl);

    try {
      const res = await apiClient.getMarketCandles({
        timeframe: timeframeRef.current,
        limit: 500,
        before: earliestIsoRef.current,
        includeForming: false,
      });

      if (!res.envelope?.ok || res.envelope.data.candles.length === 0) {
        exhaustedHistoryRef.current = true;
        return;
      }

      const merged = new Map<string, AggregatedCandle>();
      for (const bar of res.envelope.data.candles) {
        merged.set(bar.timestamp, bar);
      }
      for (const bar of barsMapRef.current.values()) {
        merged.set(bar.timestamp, bar);
      }

      if (merged.size === barsMapRef.current.size) {
        exhaustedHistoryRef.current = true;
        return;
      }

      renderAllBarsToChart(Array.from(merged.values()), null);
    } finally {
      fetchingOlderRef.current = false;
      setLoadingMore(false);
    }
  }, [baseUrl, renderAllBarsToChart]);

  // Initialize lightweight-charts v5 instance once
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      layout: {
        background: { type: ColorType.Solid, color: "#0B0E14" },
        textColor: "#A0A7B4",
        fontFamily: "'JetBrains Mono', monospace",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: "rgba(37, 46, 63, 0.45)" },
        horzLines: { color: "rgba(37, 46, 63, 0.45)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: "rgba(212, 175, 55, 0.45)",
          style: LineStyle.Dashed,
        },
        horzLine: {
          color: "rgba(212, 175, 55, 0.45)",
          style: LineStyle.Dashed,
        },
      },
      rightPriceScale: {
        borderColor: "#252E3F",
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: "#252E3F",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 6,
        tickMarkFormatter: (time: Time) =>
          typeof time === "number"
            ? formatAxisTime(time, tzModeRef.current)
            : String(time),
      },
      localization: {
        timeFormatter: (time: Time) =>
          typeof time === "number"
            ? formatAxisTime(time, tzModeRef.current)
            : String(time),
      },
      width: el.clientWidth,
      height: 460,
    });

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#00C087",
      downColor: "#F6465D",
      borderUpColor: "#00C087",
      borderDownColor: "#F6465D",
      wickUpColor: "#00C087",
      wickDownColor: "#F6465D",
      priceFormat: { type: "price", precision: 2, minMove: 0.01 },
    });

    const volumeSeries = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.84, bottom: 0 },
    });

    // Subtle EMA 9 line (strictly fed by real ml-service points — empty when offline)
    const ema9Series = chart.addSeries(LineSeries, {
      color: "rgba(212, 175, 55, 0.85)",
      lineWidth: 1,
      lineStyle: LineStyle.Solid,
      priceLineVisible: false,
      lastValueVisible: false,
      crosshairMarkerVisible: false,
    });

    // Step 14 Purple ML Path Cone (empty until forecastOverlay !== null)
    const forecastUpperBand = chart.addSeries(AreaSeries, {
      lineColor: "rgba(168, 85, 247, 0.45)",
      topColor: "rgba(168, 85, 247, 0.20)",
      bottomColor: "rgba(168, 85, 247, 0.03)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
      crosshairMarkerVisible: false,
    });

    const forecastLowerLine = chart.addSeries(LineSeries, {
      color: "rgba(168, 85, 247, 0.45)",
      lineWidth: 1,
      lineStyle: LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
      crosshairMarkerVisible: false,
    });

    const forecastPathSeries = chart.addSeries(LineSeries, {
      color: "#A855F7",
      lineWidth: 2,
      lineStyle: LineStyle.Dotted,
      priceLineVisible: false,
      lastValueVisible: true,
    });

    const markersPlugin = createSeriesMarkers(candleSeries, []);
    const forecastMarkers = createSeriesMarkers(forecastPathSeries, []);

    chartRef.current = chart;
    candleSeriesRef.current = candleSeries;
    volumeSeriesRef.current = volumeSeries;
    ema9SeriesRef.current = ema9Series;
    forecastUpperBandRef.current = forecastUpperBand;
    forecastLowerLineRef.current = forecastLowerLine;
    forecastPathSeriesRef.current = forecastPathSeries;
    markersPluginRef.current = markersPlugin;
    forecastMarkersRef.current = forecastMarkers;

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || typeof param.time !== "number") {
        setLegend(latestLegendRef.current);
        return;
      }
      const stored = barsMapRef.current.get(param.time);
      if (stored) {
        setLegend({
          timestamp: stored.timestamp,
          open: stored.open,
          high: stored.high,
          low: stored.low,
          close: stored.close,
          volume: stored.volume,
          volumeType: stored.volume_type,
          spreadClose: stored.spread_close,
        });
        return;
      }
      const data = param.seriesData.get(candleSeries) as
        | CandlestickData<Time>
        | undefined;
      if (data && "open" in data) {
        setLegend({
          timestamp: new Date(param.time * 1000).toISOString(),
          open: data.open,
          high: data.high,
          low: data.low,
          close: data.close,
          volume: null,
          volumeType: "none",
          spreadClose: null,
          isForming: true,
        });
      }
    });

    chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
      if (range && range.from < 20) {
        void loadOlderHistory();
      }
    });

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const { width } = entry.contentRect;
      if (width > 0) {
        chart.applyOptions({ width: Math.floor(width) });
      }
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      priceLinesRef.current.clear();
      overlaySeriesRef.current.clear();
      markersPluginRef.current = null;
      forecastMarkersRef.current = null;
      candleSeriesRef.current = null;
      volumeSeriesRef.current = null;
      ema9SeriesRef.current = null;
      forecastPathSeriesRef.current = null;
      forecastUpperBandRef.current = null;
      forecastLowerLineRef.current = null;
      chart.remove();
      chartRef.current = null;
    };
  }, [loadOlderHistory]);

  // Update timezone formatting without destroying chart
  useEffect(() => {
    chartRef.current?.applyOptions({
      timeScale: {
        tickMarkFormatter: (time: Time) =>
          typeof time === "number" ? formatAxisTime(time, tzMode) : String(time),
      },
      localization: {
        timeFormatter: (time: Time) =>
          typeof time === "number" ? formatAxisTime(time, tzMode) : String(time),
      },
    });
  }, [tzMode]);

  // Load candles on timeframe or baseUrl or WS reconnect resync
  useEffect(() => {
    void fetchCandles(timeframe);
  }, [fetchCandles, timeframe, resyncCounter]);

  // Render real EMA 9 line from ml-service (never fabricated)
  useEffect(() => {
    const series = ema9SeriesRef.current;
    if (!series) return;
    if (!ema9Points || ema9Points.length === 0) {
      series.setData([]);
      return;
    }
    const sorted: LineData<Time>[] = [...ema9Points]
      .sort((a, b) => a.timestamp.localeCompare(b.timestamp))
      .map((p) => ({
        time: isoToUtcSeconds(p.timestamp),
        value: p.value,
      }));
    series.setData(sorted);
  }, [ema9Points]);

  // Render Step 14 Forecast Overlay (dashed TP/SL, blue current line, dotted purple ML path + confidence fan)
  // When forecastOverlay === null or NO_TRADE, strictly clears all forecast lines/series (zero fake overlays).
  useEffect(() => {
    const candleSeries = candleSeriesRef.current;
    const pathSeries = forecastPathSeriesRef.current;
    const upperSeries = forecastUpperBandRef.current;
    const lowerSeries = forecastLowerLineRef.current;
    const fMarkers = forecastMarkersRef.current;
    if (!candleSeries || !pathSeries || !upperSeries || !lowerSeries) return;

    // Clear previous forecast price lines
    for (const id of FORECAST_LINE_IDS) {
      const existing = priceLinesRef.current.get(id);
      if (existing) {
        candleSeries.removePriceLine(existing);
        priceLinesRef.current.delete(id);
      }
    }

    if (
      !forecastOverlay ||
      forecastOverlay.direction === "NEUTRAL" ||
      latestBarTimeSecRef.current === null
    ) {
      pathSeries.setData([]);
      upperSeries.setData([]);
      lowerSeries.setData([]);
      fMarkers?.setMarkers([]);
      return;
    }

    const startSec = latestBarTimeSecRef.current;
    const horizonSec = forecastOverlay.horizonMinutes * 60;
    const midSec = Math.floor(startSec + horizonSec / 2) as UTCTimestamp;
    const endSec = Math.floor(startSec + horizonSec) as UTCTimestamp;

    const midTarget =
      (forecastOverlay.entryPrice + forecastOverlay.targetPrice) / 2;
    const midHigh =
      (forecastOverlay.entryPrice + forecastOverlay.intervalHigh) / 2;
    const midLow =
      (forecastOverlay.entryPrice + forecastOverlay.intervalLow) / 2;

    const pathPoints: LineData<Time>[] = [
      { time: startSec as UTCTimestamp, value: forecastOverlay.entryPrice },
      { time: midSec, value: midTarget },
      { time: endSec, value: forecastOverlay.targetPrice },
    ];
    const upperPoints: AreaData<Time>[] = [
      { time: startSec as UTCTimestamp, value: forecastOverlay.entryPrice },
      { time: midSec, value: midHigh },
      { time: endSec, value: forecastOverlay.intervalHigh },
    ];
    const lowerPoints: LineData<Time>[] = [
      { time: startSec as UTCTimestamp, value: forecastOverlay.entryPrice },
      { time: midSec, value: midLow },
      { time: endSec, value: forecastOverlay.intervalLow },
    ];

    pathSeries.setData(pathPoints);
    upperSeries.setData(upperPoints);
    lowerSeries.setData(lowerPoints);
    fMarkers?.setMarkers([
      {
        time: endSec,
        position: "inBar",
        color: "#A855F7",
        shape: "circle",
        text: `Target $${forecastOverlay.targetPrice.toFixed(2)}`,
      },
    ]);

    // Solid blue current-price reference line
    priceLinesRef.current.set(
      "__aurum_current",
      candleSeries.createPriceLine({
        price: forecastOverlay.entryPrice,
        color: "#3B82F6",
        lineWidth: 1,
        lineStyle: LineStyle.Solid,
        axisLabelVisible: true,
        title: "Current",
      })
    );

    if (
      forecastOverlay.takeProfit !== null &&
      forecastOverlay.takeProfit !== undefined
    ) {
      priceLinesRef.current.set(
        "__aurum_tp",
        candleSeries.createPriceLine({
          price: forecastOverlay.takeProfit,
          color: "#00C087",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: `TP $${forecastOverlay.takeProfit.toFixed(2)}`,
        })
      );
    }

    if (
      forecastOverlay.stopLoss !== null &&
      forecastOverlay.stopLoss !== undefined
    ) {
      priceLinesRef.current.set(
        "__aurum_sl",
        candleSeries.createPriceLine({
          price: forecastOverlay.stopLoss,
          color: "#F6465D",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: `SL $${forecastOverlay.stopLoss.toFixed(2)}`,
        })
      );
    }
  }, [forecastOverlay, barCount]);

  // Persist historical model predictions on chart:
  // Green arrowUp / Red arrowDown at each predicted candle + dashed trajectory ending at predicted_close.
  useEffect(() => {
    const chart = chartRef.current;
    const markersPlugin = markersPluginRef.current;
    if (!chart || !markersPlugin || barCount === 0) return;

    const clearHistorySeries = () => {
      for (const s of historyPredSeriesRef.current) {
        try {
          chart.removeSeries(s);
        } catch {
          // ignore if chart already disposed
        }
      }
      historyPredSeriesRef.current = [];
    };

    if (timeframe !== "15min" && timeframe !== "1h") {
      clearHistorySeries();
      markersPlugin.setMarkers([]);
      return;
    }

    let cancelled = false;
    const url = `${baseUrl}/api/predictions/history?horizon=15min&limit=50`;
    fetch(url)
      .then((r) => (r.ok ? r.json() : null))
      .then((json: any) => {
        if (cancelled || !chartRef.current || !markersPluginRef.current) return;
        clearHistorySeries();
        const rows: any[] = Array.isArray(json?.data?.predictions)
          ? json.data.predictions
          : Array.isArray(json?.data)
            ? json.data
            : [];

        const directional = rows
          .filter(
            (p) =>
              p &&
              (p.direction === "BULLISH" || p.direction === "BEARISH") &&
              typeof p.reference_candle_ts === "string" &&
              typeof p.reference_price === "number" &&
              typeof p.predicted_close === "number"
          )
          .sort(
            (a, b) =>
              Date.parse(a.reference_candle_ts) - Date.parse(b.reference_candle_ts)
          );

        const markers: SeriesMarker<Time>[] = [];
        const seenTime = new Set<number>();
        for (const p of directional) {
          const tSec = Number(isoToUtcSeconds(p.reference_candle_ts));
          if (!Number.isFinite(tSec) || seenTime.has(tSec)) continue;
          seenTime.add(tSec);
          const isUp = p.direction === "BULLISH";
          const isTrade = p.decision === "BUY" || p.decision === "SELL";
          markers.push({
            time: tSec as UTCTimestamp,
            position: isUp ? "belowBar" : "aboveBar",
            color: isUp ? "#10B981" : "#F43F5E",
            shape: isUp ? "arrowUp" : "arrowDown",
            size: 0.5,
            text: isTrade ? `${p.decision} ${Number(p.predicted_close).toFixed(0)}` : "",
          });
        }
        markersPluginRef.current.setMarkers(markers);

        // Draw start -> predicted endpoint dashed segments for the most recent 12 directional predictions
        const recent = directional.slice(-12);
        for (const p of recent) {
          const tStart = Number(isoToUtcSeconds(p.reference_candle_ts));
          const tEndRaw = p.target_candle_ts
            ? Number(isoToUtcSeconds(p.target_candle_ts))
            : tStart + 3600;
          const tEnd = tEndRaw > tStart ? tEndRaw : tStart + 3600;
          if (!Number.isFinite(tStart) || !Number.isFinite(tEnd)) continue;
          const isUp = p.direction === "BULLISH";
          const color = isUp ? "rgba(16, 185, 129, 0.75)" : "rgba(244, 63, 94, 0.75)";
          const seg = chartRef.current.addSeries(LineSeries, {
            color,
            lineWidth: p.decision === "BUY" || p.decision === "SELL" ? 2 : 1,
            lineStyle: LineStyle.Dashed,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
          });
          seg.setData([
            { time: tStart as UTCTimestamp, value: Number(p.reference_price) },
            { time: tEnd as UTCTimestamp, value: Number(p.predicted_close) },
          ]);
          historyPredSeriesRef.current.push(seg);
        }
      })
      .catch(() => {
        // non-blocking overlay
      });

    return () => {
      cancelled = true;
      clearHistorySeries();
    };
  }, [baseUrl, timeframe, barCount, closedCandleSeq]);

  // Focus chart if requested (e.g. clicking a pattern on Technical Analysis)
  useEffect(() => {
    if (focusTimestamp && barCount > 0) {
      focusChartAtTimestamp(focusTimestamp);
    }
  }, [focusTimestamp, barCount, focusChartAtTimestamp]);

  // Live update forming 15m candle from WebSocket price updates
  useEffect(() => {
    if (timeframe !== "15min" || !formingCandle || !candleSeriesRef.current) {
      return;
    }
    const sec = Number(isoToUtcSeconds(formingCandle.timestamp));
    if (barsMapRef.current.has(sec)) return;

    try {
      candleSeriesRef.current.update(toCandlestickPoint(formingCandle));
      latestBarTimeSecRef.current = sec;
      if (
        volumeSeriesRef.current &&
        formingCandle.volume !== null &&
        hasTickVolume
      ) {
        volumeSeriesRef.current.update({
          time: sec as UTCTimestamp,
          value: formingCandle.volume,
          color:
            formingCandle.close >= formingCandle.open
              ? "rgba(212, 175, 55, 0.35)"
              : "rgba(246, 70, 93, 0.35)",
        });
      }
      const nextLegend: LegendBar = {
        timestamp: formingCandle.timestamp,
        open: formingCandle.open,
        high: formingCandle.high,
        low: formingCandle.low,
        close: formingCandle.close,
        volume: formingCandle.volume,
        volumeType: formingCandle.volume !== null ? "tick" : "none",
        spreadClose: null,
        isForming: true,
      };
      latestLegendRef.current = nextLegend;
      setLegend(nextLegend);
    } catch {
      void fetchCandles(timeframe);
    }
  }, [formingCandle, timeframe, hasTickVolume, fetchCandles]);

  // Solidify completed candle on WS candle_closed event
  useEffect(() => {
    if (closedCandleSeq === 0 || !lastClosedCandle) return;
    if (
      timeframe === "15min" &&
      lastClosedCandle.timeframe === "15min" &&
      candleSeriesRef.current
    ) {
      const c = lastClosedCandle.candle;
      const sec = Number(isoToUtcSeconds(c.timestamp));
      barsMapRef.current.set(sec, c);
      latestBarTimeSecRef.current = sec;
      try {
        candleSeriesRef.current.update(toCandlestickPoint(c));
        if (
          volumeSeriesRef.current &&
          c.volume_type === "tick" &&
          c.volume !== null
        ) {
          volumeSeriesRef.current.update({
            time: sec as UTCTimestamp,
            value: c.volume,
            color:
              c.close >= c.open
                ? "rgba(0, 192, 135, 0.35)"
                : "rgba(246, 70, 93, 0.35)",
          });
        }
        setBarCount(barsMapRef.current.size);
      } catch {
        void fetchCandles("15min");
      }
    } else {
      void fetchCandles(timeframe);
    }
  }, [closedCandleSeq, lastClosedCandle, timeframe, fetchCandles]);

  const dailyDelta = price?.daily_change_abs ?? null;
  const dailyPct = price?.daily_change_pct ?? null;
  const dailyColor =
    dailyDelta === null
      ? "text-[#A0A7B4]"
      : dailyDelta >= 0
        ? "text-[#00C087]"
        : "text-[#F6465D]";

  return (
    <section
      aria-label="XAU/USD Candlestick Chart"
      className="bg-[#111622] border border-white/[0.06] rounded-2xl overflow-hidden"
    >
      {/* Institutional Chart Header Bar */}
      <div className="px-5 py-3.5 border-b border-white/[0.06] flex flex-wrap items-center justify-between gap-3">
        {/* Left: XAU/USD + Spot Gold + Live Mid + Daily Change + Bid/Ask/Spread */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 min-w-0">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold text-white tracking-tight">
              XAU/USD
            </h2>
            <span className="px-2 py-0.5 rounded bg-[#D4AF37]/15 border border-[#D4AF37]/35 font-mono text-[10px] font-medium text-[#D4AF37] whitespace-nowrap">
              Spot Gold
            </span>
          </div>

          <div className="flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-lg font-semibold text-white">
              {price?.price !== null && price?.price !== undefined
                ? `$${price.price.toFixed(2)}`
                : "—"}
            </span>
            {dailyDelta !== null && dailyPct !== null ? (
              <span className={`text-xs font-medium ${dailyColor}`}>
                {dailyDelta >= 0 ? "+" : ""}
                {dailyDelta.toFixed(2)} ({dailyPct >= 0 ? "+" : ""}
                {dailyPct.toFixed(2)}%)
              </span>
            ) : (
              <span className="text-xs text-[#A0A7B4]">NY 17:00 Δ —</span>
            )}
          </div>

          <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[11px] tabular-nums text-[#A0A7B4]">
            <span>
              Bid{" "}
              <strong className="text-white font-medium">
                {price?.bid !== null && price?.bid !== undefined
                  ? price.bid.toFixed(2)
                  : "—"}
              </strong>
            </span>
            <span className="text-[#252E3F]">·</span>
            <span>
              Ask{" "}
              <strong className="text-white font-medium">
                {price?.ask !== null && price?.ask !== undefined
                  ? price.ask.toFixed(2)
                  : "—"}
              </strong>
            </span>
            <span className="text-[#252E3F]">·</span>
            <span>
              Spd{" "}
              <strong className="text-white font-medium">
                {price?.spread !== null && price?.spread !== undefined
                  ? `$${price.spread.toFixed(2)}`
                  : "—"}
              </strong>
              {price?.spread_is_assumed && price?.spread !== null ? (
                <span className="ml-1 text-[9px] text-[#D4AF37]">EST</span>
              ) : null}
            </span>
          </div>
        </div>

        {/* Right: Timeframe Switcher + TZ + Rescan */}
        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Chart timeframe"
            className="inline-flex items-center rounded-lg bg-[#090D16] border border-white/[0.06] p-0.5"
          >
            {TIMEFRAMES.map((tf) => {
              const active = timeframe === tf.id;
              return (
                <button
                  key={tf.id}
                  type="button"
                  onClick={() => setTimeframe(tf.id)}
                  className={`px-2.5 py-1 rounded-md text-xs font-mono font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? "bg-[#10B981]/20 text-[#10B981] border border-[#10B981]/30"
                      : "text-[#A0A7B4] hover:text-white"
                  }`}
                >
                  {tf.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() =>
              setTzMode((prev) => (prev === "UTC" ? "LOCAL" : "UTC"))
            }
            className="px-2.5 py-1.5 rounded-md bg-[#151A23] border border-[#252E3F] font-mono text-[11px] text-[#A0A7B4] hover:text-white transition-colors whitespace-nowrap cursor-pointer"
          >
            {tzMode}
          </button>

          {onRescan ? (
            <button
              type="button"
              onClick={onRescan}
              disabled={rescanning}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] disabled:opacity-60 font-mono text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw
                className={`w-3.5 h-3.5 ${rescanning ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span>{rescanning ? "Scanning" : "Rescan"}</span>
            </button>
          ) : null}
        </div>
      </div>

      {/* Sub-Bar: Crosshair OHLC Legend + Minimal Overlay Legend */}
      <div className="px-4 py-2 bg-[#151A23]/80 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs font-mono tabular-nums min-h-[34px]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          {legend ? (
            <>
              <span className="text-[#A0A7B4]">
                {formatLegendTime(legend.timestamp, tzMode)}
                {legend.isForming ? (
                  <span className="ml-1.5 text-[10px] text-[#D4AF37]">
                    FORMING
                  </span>
                ) : null}
              </span>
              <span>
                <span className="text-[#A0A7B4]">O </span>
                <span className="text-white">{legend.open.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-[#A0A7B4]">H </span>
                <span className="text-[#00C087]">{legend.high.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-[#A0A7B4]">L </span>
                <span className="text-[#F6465D]">{legend.low.toFixed(2)}</span>
              </span>
              <span>
                <span className="text-[#A0A7B4]">C </span>
                <span className="text-white">{legend.close.toFixed(2)}</span>
              </span>
              {legend.volume !== null && legend.volumeType === "tick" ? (
                <span>
                  <span className="text-[#A0A7B4]">Vol </span>
                  <span className="text-white">
                    {legend.volume.toLocaleString()}
                  </span>
                </span>
              ) : null}
            </>
          ) : (
            <span className="text-[#A0A7B4]">
              {loadingMore
                ? "Loading older bars..."
                : `${barCount.toLocaleString()} bars · Hover bars to inspect OHLC`}
            </span>
          )}
        </div>

        <div className="flex items-center gap-4 text-[11px] shrink-0">
          <span className="inline-flex items-center gap-1.5 text-[#A0A7B4]">
            <span
              className="inline-block w-3 h-0.5 bg-[#D4AF37]"
              aria-hidden="true"
            />
            <span>EMA 9</span>
          </span>
          <span className="inline-flex items-center gap-1.5 text-[#A0A7B4]">
            <span
              className="inline-block w-3 border-t-2 border-dotted border-[#A855F7]"
              aria-hidden="true"
            />
            <span>
              ML path{" "}
              {!forecastOverlay ? (
                <span className="text-[#A0A7B4]/60">(Step 14)</span>
              ) : null}
            </span>
          </span>
        </div>
      </div>

      {/* Chart Canvas with Honest Empty / Loading Overlay */}
      <div className="relative bg-[#0B0E14] min-h-[460px]">
        <div ref={containerRef} className="w-full h-[460px]" />

        {loading ? (
          <div className="absolute inset-0 bg-[#0B0E14]/80 flex items-center justify-center">
            <span className="font-mono text-xs text-[#A0A7B4]">
              Loading {timeframe} XAU/USD candles...
            </span>
          </div>
        ) : error ? (
          <div className="absolute inset-0 bg-[#0B0E14]/90 flex flex-col items-center justify-center gap-2 px-6 text-center">
            <span className="font-mono text-xs text-[#F6465D]">{error}</span>
          </div>
        ) : barCount === 0 ? (
          <div className="absolute inset-0 bg-[#0B0E14]/90 flex flex-col items-center justify-center gap-3 px-6 text-center">
            <div className="text-sm font-medium text-white">
              No Completed {timeframe.toUpperCase()} Candles Stored Yet
            </div>
            <p className="text-xs text-[#A0A7B4] max-w-md leading-relaxed">
              AURUM never fabricates or simulates chart candles. Configure
              PostgreSQL and a market data provider (OANDA or Twelve Data), then
              run Historical Backfill in Settings to populate real XAU/USD
              history.
            </p>
            {onOpenSettings ? (
              <button
                type="button"
                onClick={onOpenSettings}
                className="px-3.5 py-1.5 rounded-md text-xs font-medium bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] transition-colors cursor-pointer"
              >
                Open Market Data Operations
              </button>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  );
});
