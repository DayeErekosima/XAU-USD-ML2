import type {
  API_ERROR_CODES,
  DATA_STATUSES,
  DECISIONS,
  MARKET_PROVIDERS,
  MODEL_STATUSES,
  PREDICTION_HORIZONS,
  SIGNAL_TIERS,
  STORED_TIMEFRAMES,
  SYMBOL,
  TIMEFRAMES,
  WS_MESSAGE_TYPES,
} from "./constants.ts";

export type AurumSymbol = typeof SYMBOL;
export type Horizon = (typeof PREDICTION_HORIZONS)[number];
export type Timeframe = (typeof TIMEFRAMES)[number];
export type StoredTimeframe = (typeof STORED_TIMEFRAMES)[number];
export type DataStatus = (typeof DATA_STATUSES)[number];
export type ModelStatus = (typeof MODEL_STATUSES)[number];
export type Decision = (typeof DECISIONS)[number];
export type SignalTier = (typeof SIGNAL_TIERS)[number];
export type ApiErrorCode = (typeof API_ERROR_CODES)[number];
export type ReservedWsMessageType = (typeof WS_MESSAGE_TYPES)[number];
export type MarketProvider = (typeof MARKET_PROVIDERS)[number];
export type VolumeType = "none" | "tick";
export type CircuitState = "CLOSED" | "OPEN";
export type TradingSessionName = "SYDNEY" | "TOKYO" | "LONDON" | "NEW_YORK";
export type WsConnectionState =
  | "CONNECTED"
  | "RECONNECTING"
  | "POLLING_FALLBACK"
  | "OFFLINE";

export type DataQualityEventType =
  | "MISSING_CANDLE"
  | "REJECTED_CANDLE"
  | "DUPLICATE_CANDLE"
  | "REVISION"
  | "SUSPECT_MOVE"
  | "STALE_DATA"
  | "PROVIDER_ERROR"
  | "PROVIDER_FAILOVER";

export interface ApiMeta {
  symbol: AurumSymbol;
  data_status: DataStatus;
  source: string;
  as_of: string;
  generated_at: string;
  notes: string[];
}

export interface ApiError {
  code: ApiErrorCode;
  message: string;
  retryable: boolean;
}

export interface ApiSuccessEnvelope<T> {
  ok: true;
  data: T;
  meta: ApiMeta;
}

export interface ApiErrorEnvelope {
  ok: false;
  error: ApiError;
  meta: ApiMeta;
}

export type Envelope<T> = ApiSuccessEnvelope<T> | ApiErrorEnvelope;

export interface Candle {
  symbol: AurumSymbol;
  timeframe: Timeframe;
  /** Candle OPEN timestamp in UTC ISO-8601 ending in "Z" */
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  spread_close: number | null;
  volume: number | null;
  volume_type: VolumeType;
  data_source: MarketProvider;
  is_complete: boolean;
}

export interface AggregatedCandle extends Candle {
  constituents?: number;
  partial?: boolean;
}

export interface WsMessage<T = Record<string, unknown>> {
  type: ReservedWsMessageType | (string & {});
  ts: string;
  data: T;
}

export interface WsCandleClosedPayload {
  timeframe: StoredTimeframe;
  candle: Candle;
}

export interface WsHeartbeatPayload {
  server_time: string;
  clients: number;
}

export interface WsAnalysisUpdatedPayload {
  as_of_candle: string;
}

export interface ConfigStatus {
  activeProvider: MarketProvider;
  fallbackProvider: MarketProvider;
  oandaEnv: "practice" | "live";
  oanda: boolean;
  twelveData: boolean;
  database: boolean;
  gemini: boolean;
  adminToken: boolean;
  mlService: boolean;
  finnhub: boolean;
  fred: boolean;
}

export type DatabaseHealthStatus = "CONNECTED" | "NOT_CONFIGURED" | "UNAVAILABLE";

export interface DatabaseHealth {
  status: DatabaseHealthStatus;
  latency_ms: number | null;
  migrations_applied: string[];
  error?: string;
}

export interface ProviderHealthSummary {
  active: MarketProvider;
  configured: boolean;
  circuit_state: CircuitState;
  last_success_at: string | null;
}

export interface MlServiceHealthSummary {
  configured: boolean;
  status: "HEALTHY" | "NOT_CONFIGURED" | "UNAVAILABLE";
  latency_ms: number | null;
}

export interface HealthPayload {
  service: "gateway";
  version: string;
  uptime_s: number;
  server_time: string;
  database: DatabaseHealth;
  config: ConfigStatus;
  provider?: ProviderHealthSummary;
  ml_service?: MlServiceHealthSummary;
}

export interface SessionInfo {
  active_sessions: TradingSessionName[];
  overlap: string | null;
  trading_day_open: string;
}

export interface FormingCandleSnapshot {
  timestamp: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number | null;
  is_complete: false;
}

export interface MarketPricePayload {
  price: number | null;
  bid: number | null;
  ask: number | null;
  spread: number | null;
  bid_ask_available: boolean;
  spread_is_assumed: boolean;
  forming_candle: FormingCandleSnapshot | null;
  previous_close: number | null;
  daily_change_abs: number | null;
  daily_change_pct: number | null;
  sessions: SessionInfo;
  provider: MarketProvider | null;
  provider_timestamp: string | null;
  fetched_at: string | null;
  age_seconds: number | null;
  volume: number | null;
  volume_type: VolumeType;
}

export interface MarketCandlesPayload {
  timeframe: Timeframe;
  candles: AggregatedCandle[];
  forming_candle: FormingCandleSnapshot | null;
  count: number;
}

export interface MarketHistoryGap {
  timestamp: string;
  event_type: "MISSING_CANDLE";
}

export interface MarketHistoryPayload {
  timeframe: StoredTimeframe;
  candles: Candle[];
  gaps: MarketHistoryGap[];
  next_cursor: string | null;
  page_size: number;
}

export interface TimeframeInventoryStats {
  count: number;
  earliest: string | null;
  latest: string | null;
}

export interface CreditUsageStatus {
  provider: MarketProvider;
  credits_used_today: number;
  requests_today: number;
  daily_limit: number | null;
  per_minute_limit: number | null;
  remaining_daily_pct: number | null;
}

export interface BackfillStatus {
  state: "IDLE" | "RUNNING" | "COMPLETED" | "FAILED";
  progress_pct: number;
  candles_inserted: number;
  earliest_reached: string | null;
  error: string | null;
}

export interface MarketStatusPayload {
  server_time: string;
  market_open: boolean;
  sessions: SessionInfo;
  next_open: string | null;
  next_close: string | null;
  active_provider: MarketProvider;
  fallback_active: boolean;
  data_status: DataStatus;
  poll_interval_effective_s: number;
  stale_after_s: number;
  last_success_at: string | null;
  last_error: string | null;
  consecutive_failures: number;
  circuit_state: CircuitState;
  credits: CreditUsageStatus;
  candles_15m: TimeframeInventoryStats;
  candles_1d: TimeframeInventoryStats;
  gaps: {
    last_24h: number;
    last_7d: number;
  };
  backfill: BackfillStatus;
}

export interface DataQualityEventItem {
  id: number;
  symbol: string;
  timeframe: string | null;
  event_type: DataQualityEventType;
  candle_timestamp: string | null;
  details: Record<string, unknown> | null;
  detected_at: string;
  resolved_at: string | null;
}

export interface DataQualityEventsPayload {
  events: DataQualityEventItem[];
  count: number;
}

export interface SoakMissingByDate {
  date: string;
  count: number;
}

export interface SoakReportPayload {
  window_hours: number;
  from: string;
  to: string;
  expected_15m_slots: number;
  stored_15m_candles: number;
  coverage_pct: number;
  duplicate_count: number;
  invalid_ohlc_count: number;
  missing_events_by_date: SoakMissingByDate[];
  revision_count: number;
  rejected_count: number;
  p95_ingestion_latency_s: number | null;
  spread_coverage_pct: number;
  active_provider: MarketProvider;
  data_status: DataStatus;
}

// ============================================================
// Steps 6 & 8 — ML Service Analysis & Structure Contracts
// ============================================================

export interface MlHealthPayload {
  service: string;
  status: string;
  version?: string;
  uptime_s?: number;
  models_loaded?: boolean;
  database_ok?: boolean;
  latency_ms: number;
}

export type IndicatorValueMap = Record<string, number | string | boolean | null>;

export interface IndicatorsLatestPayload {
  timeframe: Timeframe;
  as_of_candle: string | null;
  volume_type: VolumeType;
  values: IndicatorValueMap;
}

export interface IndicatorSeriesPoint {
  timestamp: string;
  values: Record<string, number | null>;
}

export interface IndicatorsSeriesPayload {
  timeframe: Timeframe;
  names: string[];
  points: IndicatorSeriesPoint[];
}

export interface IndicatorCatalogItem {
  name: string;
  label: string;
  category: "trend" | "momentum" | "volatility" | "volume";
  description: string;
  requires_volume?: boolean;
}

export interface IndicatorCatalogPayload {
  indicators: IndicatorCatalogItem[];
}

export interface CandlestickPatternItem {
  timestamp: string;
  timeframe: Timeframe;
  pattern: string;
  direction: "BULLISH" | "BEARISH" | "NEUTRAL";
  strength: number | null;
  price?: number | null;
}

export interface PatternsPayload {
  timeframe: Timeframe;
  patterns: CandlestickPatternItem[];
}

export interface SupportResistanceLevel {
  id?: string;
  kind: "SUPPORT" | "RESISTANCE" | "PDH" | "PDL" | "PIVOT" | "PSYCHOLOGICAL";
  price: number;
  zone_low?: number | null;
  zone_high?: number | null;
  touches?: number | null;
  strength?: number | null;
  timeframe?: Timeframe;
  label?: string;
}

export interface SupplyDemandZone {
  id?: string;
  kind: "SUPPLY" | "DEMAND";
  low: number;
  high: number;
  created_at: string;
  mitigated?: boolean;
  strength?: number | null;
}

export interface LevelsPayload {
  timeframe: Timeframe;
  as_of_candle: string | null;
  pdh: number | null;
  pdl: number | null;
  levels: SupportResistanceLevel[];
  zones: SupplyDemandZone[];
}

export interface SwingPoint {
  timestamp: string;
  price: number;
  kind: "HH" | "HL" | "LH" | "LL" | "HIGH" | "LOW";
}

export interface StructureBreak {
  timestamp: string;
  kind: "BOS" | "CHOCH";
  direction: "BULLISH" | "BEARISH";
  level: number;
}

export interface StructurePayload {
  timeframe: Timeframe;
  as_of_candle: string | null;
  trend: "BULLISH" | "BEARISH" | "RANGING" | "UNKNOWN";
  swings: SwingPoint[];
  breaks: StructureBreak[];
}

export interface RegimePoint {
  timestamp: string;
  regime: string;
  volatility_state?: string | null;
  trend_strength?: number | null;
}

export interface RegimeSeriesPayload {
  timeframe: Timeframe;
  current_regime: string | null;
  series: RegimePoint[];
}

export type MtfAlignmentState =
  | "STRONG_BULLISH"
  | "BULLISH"
  | "MIXED"
  | "BEARISH"
  | "STRONG_BEARISH"
  | "UNKNOWN";

export interface MtfTimeframeSummary {
  timeframe: Timeframe;
  trend_score: number | null; // -100..+100
  bias: "BULLISH" | "BEARISH" | "NEUTRAL" | "UNKNOWN";
  ema_alignment: string | null;
  rsi_14: number | null;
  adx_14: number | null;
  supertrend: "BULLISH" | "BEARISH" | null;
  regime: string | null;
  as_of_candle: string | null;
}

export interface MtfAnalysisPayload {
  as_of_candle: string | null;
  overall_alignment: MtfAlignmentState;
  alignment_score: number | null; // -100..+100
  daily_bias: "BULLISH" | "BEARISH" | "NEUTRAL" | "UNKNOWN";
  countertrend_alert: boolean;
  countertrend_message: string | null;
  timeframes: MtfTimeframeSummary[];
}

export interface AnalysisSnapshotPayload {
  timeframe: Horizon;
  as_of_candle: string | null;
  regime: string | null;
  volatility_regime: string | null;
  trend_bias: "BULLISH" | "BEARISH" | "NEUTRAL" | "UNKNOWN";
  indicators: IndicatorValueMap;
  volume_type: VolumeType;
  structure_trend: "BULLISH" | "BEARISH" | "RANGING" | "UNKNOWN";
  nearest_support: number | null;
  nearest_resistance: number | null;
}

/**
 * Typed ML Forecast Overlay contract wired for Step 14 trained models.
 * Must remain `null` while model_status === "NOT_TRAINED".
 */
export interface ForecastOverlay {
  direction: "BULLISH" | "BEARISH" | "NEUTRAL";
  decision?: Decision;
  horizonMinutes: 15 | 60;
  entryPrice: number;
  targetPrice: number;
  expectedMoveUsd?: number | null;
  directionalProbPct?: number | null;
  intervalLow: number;
  intervalHigh: number;
  takeProfit?: number | null;
  stopLoss?: number | null;
  slDistanceUsd?: number | null;
  structureBasis?: string | null;
  macroTrendNotice?: string | null;
  asOfCandle?: string | null;
  confidencePct?: number | null;
  modelStatus?: ModelStatus;
}

// ============================================================
// Step 9 — Economic Calendar & Macro Context Contracts
// ============================================================

export type EconomicEventImpact = "low" | "medium" | "high" | "unknown";

export interface EconomicEventItem {
  id: number;
  provider: string;
  provider_event_id: string | null;
  country: string;
  event: string;
  category: string;
  impact: EconomicEventImpact;
  scheduled_at: string;
  actual: number | null;
  forecast: number | null;
  previous: number | null;
  unit: string | null;
  fetched_at: string;
  updated_at: string;
}

export interface NextHighImpactEvent {
  event: string;
  country: string;
  scheduled_at: string;
  minutes_until: number;
  impact: EconomicEventImpact;
}

export interface EventRiskPayload {
  in_risk_window: boolean;
  window_minutes_before: number;
  window_minutes_after: number;
  next_high_impact: NextHighImpactEvent | null;
  active_events: EconomicEventItem[];
}

export interface EconomicCalendarPayload {
  from: string;
  to: string;
  impact_filter: EconomicEventImpact | "all";
  events: EconomicEventItem[];
  count: number;
}

export type FredSeriesId = "DFII10" | "DGS10" | "DTWEXBGS" | "T10YIE";

export interface MacroSeriesPoint {
  date: string;
  value: number;
  available_at: string;
}

export interface MacroSeriesSummary {
  series_id: FredSeriesId;
  label: string;
  subtitle: string;
  unit: string;
  gold_relationship: "INVERSE" | "MIXED" | "DIRECT";
  latest_value: number | null;
  latest_date: string | null;
  previous_value: number | null;
  daily_change: number | null;
  available_at: string | null;
  source: string;
  history: MacroSeriesPoint[];
}

export interface MacroContextPayload {
  series: MacroSeriesSummary[];
  as_of: string | null;
}

export interface ContextProviderStatus {
  configured: boolean;
  status: "OK" | "NOT_CONFIGURED" | "UNAVAILABLE";
  last_fetch_at: string | null;
  error: string | null;
}

export interface ContextStatusPayload {
  finnhub: ContextProviderStatus;
  fred: ContextProviderStatus;
}

export type SelfTestStatus = "PASS" | "FAIL" | "SKIPPED";

export type SelfTestCheckName =
  | "config_loaded"
  | "db_connect"
  | "migrations_applied"
  | "candle_insert_roundtrip"
  | "candle_constraint_rejects_invalid"
  | "calendar_dst_sanity"
  | "htf_aggregation_sanity"
  | "active_provider_connectivity"
  | "ingest_idempotency"
  | "ws_loopback_handshake"
  | "snapshot_freshness"
  | "ml_service_reachable"
  | "finnhub_status"
  | "fred_status"
  | "event_risk_computes";

export interface SelfTestCheckResult {
  name: SelfTestCheckName;
  status: SelfTestStatus;
  duration_ms: number;
  message: string;
  details?: Record<string, unknown>;
}

export interface SelfTestPayload {
  overall: "PASS" | "FAIL" | "PARTIAL";
  executed_at: string;
  zero_rows_persisted: true;
  checks: SelfTestCheckResult[];
}
