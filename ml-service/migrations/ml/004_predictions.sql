-- ML Service Migration 004: Persisted Dual-Horizon Predictions & Outcomes (Step 14)
CREATE TABLE IF NOT EXISTS ml_predictions (
  id uuid PRIMARY KEY,
  symbol text NOT NULL CHECK (symbol = 'XAU/USD'),
  horizon text NOT NULL CHECK (horizon IN ('15min', '1h')),
  pipeline_version text NOT NULL DEFAULT 'optionA-v1',
  reference_candle_ts timestamptz NOT NULL,
  target_candle_ts timestamptz NOT NULL,
  reference_price numeric(12,5) NOT NULL,
  p_up double precision NOT NULL,
  p_neutral double precision NOT NULL,
  p_down double precision NOT NULL,
  direction text NOT NULL CHECK (direction IN ('BULLISH', 'BEARISH', 'NEUTRAL')),
  predicted_close numeric(12,5) NOT NULL,
  interval_low numeric(12,5) NOT NULL,
  interval_high numeric(12,5) NOT NULL,
  expected_move_usd double precision NOT NULL,
  expected_move_pct double precision NOT NULL,
  confidence_score double precision NOT NULL,
  tier text NOT NULL,
  decision text NOT NULL CHECK (decision IN ('BUY', 'SELL', 'NO_TRADE')),
  disagreement double precision NOT NULL DEFAULT 0,
  confluence jsonb NOT NULL,
  gates jsonb NOT NULL,
  trade_setup jsonb NULL,
  per_model jsonb NOT NULL,
  regime jsonb NOT NULL,
  ensemble_version text NOT NULL,
  feature_schema_hash text NOT NULL,
  status text NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'MATURED', 'VOID', 'SKIPPED')),
  actual_close numeric(12,5) NULL,
  actual_high numeric(12,5) NULL,
  actual_low numeric(12,5) NULL,
  actual_direction text NULL,
  outcome text NULL CHECK (outcome IN ('CORRECT', 'INCORRECT', 'NEUTRAL_PREDICTION', 'VOID')),
  abs_error_usd double precision NULL,
  evaluated_at timestamptz NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (symbol, horizon, target_candle_ts, pipeline_version)
);

CREATE INDEX IF NOT EXISTS idx_ml_predictions_horizon_ts ON ml_predictions (horizon, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ml_predictions_status ON ml_predictions (status, target_candle_ts);

ALTER TABLE ml_predictions ENABLE ROW LEVEL SECURITY;
