-- AURUM Gateway Migration 001: Market Core Tables
-- Applies strict XAU/USD domain constraints, UTC alignment checks,
-- performance indexes, and Row Level Security (no public policies).

CREATE TABLE IF NOT EXISTS market_candles (
  id bigserial PRIMARY KEY,
  symbol text NOT NULL CHECK (symbol = 'XAU/USD'),
  timeframe text NOT NULL CHECK (timeframe IN ('15min', '1d')),
  timestamp timestamptz NOT NULL, -- candle OPEN time in UTC
  open numeric(12,5) NOT NULL,
  high numeric(12,5) NOT NULL,
  low numeric(12,5) NOT NULL,
  close numeric(12,5) NOT NULL,
  spread_close numeric(10,5) NULL, -- real (ask_close - bid_close) when provided by OANDA, else null
  volume numeric(20,4) NULL,
  volume_type text NOT NULL DEFAULT 'none' CHECK (volume_type IN ('none', 'tick')),
  data_source text NOT NULL, -- 'oanda' | 'twelvedata'
  created_at timestamptz NOT NULL DEFAULT now(),
  CONSTRAINT uq_candle UNIQUE (symbol, timeframe, timestamp),
  CONSTRAINT ck_positive CHECK (open > 0 AND high > 0 AND low > 0 AND close > 0),
  CONSTRAINT ck_high CHECK (high >= GREATEST(open, close) AND high >= low),
  CONSTRAINT ck_low CHECK (low <= LEAST(open, close)),
  CONSTRAINT ck_aligned CHECK (
    EXTRACT(SECOND FROM (timestamp AT TIME ZONE 'UTC')) = 0
    AND (
      (timeframe = '15min' AND EXTRACT(MINUTE FROM (timestamp AT TIME ZONE 'UTC'))::int % 15 = 0)
      OR (timeframe = '1d' AND EXTRACT(MINUTE FROM (timestamp AT TIME ZONE 'UTC'))::int = 0)
    )
  )
);

CREATE INDEX IF NOT EXISTS idx_market_candles_lookup
  ON market_candles (symbol, timeframe, timestamp DESC);

CREATE TABLE IF NOT EXISTS market_snapshot (
  symbol text PRIMARY KEY CHECK (symbol = 'XAU/USD'),
  last_price numeric(12,5),
  bid numeric(12,5) NULL,
  ask numeric(12,5) NULL,
  spread numeric(10,5) NULL,
  spread_is_assumed boolean NOT NULL DEFAULT true,
  forming_open numeric(12,5) NULL,
  forming_high numeric(12,5) NULL,
  forming_low numeric(12,5) NULL,
  forming_close numeric(12,5) NULL,
  forming_volume numeric(20,4) NULL,
  forming_timestamp timestamptz NULL,
  previous_close numeric(12,5) NULL,
  provider_timestamp timestamptz NULL,
  fetched_at timestamptz NULL,
  source text,
  data_status text NOT NULL DEFAULT 'NOT_CONFIGURED',
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
  id bigserial PRIMARY KEY,
  provider text,
  timeframe text,
  kind text CHECK (kind IN ('poll', 'candle_close', 'backfill', 'gap_repair', 'stream')),
  started_at timestamptz,
  finished_at timestamptz,
  status text,
  requested_from timestamptz,
  requested_to timestamptz,
  candles_received int,
  candles_inserted int,
  candles_duplicate int,
  candles_rejected int,
  credits_used int DEFAULT 0,
  error text,
  cursor jsonb
);

CREATE TABLE IF NOT EXISTS data_quality_events (
  id bigserial PRIMARY KEY,
  symbol text,
  timeframe text,
  event_type text CHECK (
    event_type IN (
      'MISSING_CANDLE',
      'REJECTED_CANDLE',
      'DUPLICATE_CANDLE',
      'REVISION',
      'SUSPECT_MOVE',
      'STALE_DATA',
      'PROVIDER_ERROR',
      'PROVIDER_FAILOVER'
    )
  ),
  candle_timestamp timestamptz NULL,
  details jsonb,
  detected_at timestamptz DEFAULT now(),
  resolved_at timestamptz NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_open_missing_candle_event
  ON data_quality_events (symbol, timeframe, candle_timestamp)
  WHERE event_type = 'MISSING_CANDLE' AND resolved_at IS NULL;

CREATE TABLE IF NOT EXISTS provider_usage (
  provider text NOT NULL,
  usage_date date NOT NULL,
  credits_used int DEFAULT 0,
  requests int DEFAULT 0,
  last_request_at timestamptz,
  PRIMARY KEY (provider, usage_date)
);

-- Enable Row Level Security on every gateway table with zero public policies
-- to block anonymous Supabase REST API access.
ALTER TABLE market_candles ENABLE ROW LEVEL SECURITY;
ALTER TABLE market_snapshot ENABLE ROW LEVEL SECURITY;
ALTER TABLE ingestion_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE data_quality_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE provider_usage ENABLE ROW LEVEL SECURITY;
