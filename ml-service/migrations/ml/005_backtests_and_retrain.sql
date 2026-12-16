-- Step 15 & 16: Backtest runs & Daily Challenger Retrain audit tables

CREATE TABLE IF NOT EXISTS ml_backtests (
  id UUID PRIMARY KEY,
  horizon TEXT NOT NULL CHECK (horizon IN ('15min', '1h')),
  days INTEGER NOT NULL,
  min_directional_prob DOUBLE PRECISION NOT NULL,
  min_expected_move_usd DOUBLE PRECISION NOT NULL,
  initial_balance_usd DOUBLE PRECISION NOT NULL,
  risk_per_trade_pct DOUBLE PRECISION NOT NULL,
  model_version TEXT NOT NULL,
  spread_is_assumed BOOLEAN NOT NULL DEFAULT true,
  metrics JSONB NOT NULL,
  baselines JSONB NOT NULL,
  regime_breakdown JSONB NOT NULL,
  equity_curve JSONB NOT NULL,
  trades_sample JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_ml_backtests_created
  ON ml_backtests (created_at DESC);

CREATE TABLE IF NOT EXISTS ml_retrain_runs (
  id UUID PRIMARY KEY,
  trigger_source TEXT NOT NULL,
  horizons TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('RUNNING', 'PROMOTED', 'KEPT_CHAMPION', 'FAILED')),
  started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at TIMESTAMPTZ,
  summary JSONB,
  error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_ml_retrain_runs_started
  ON ml_retrain_runs (started_at DESC);

ALTER TABLE ml_backtests ENABLE ROW LEVEL SECURITY;
ALTER TABLE ml_retrain_runs ENABLE ROW LEVEL SECURITY;
