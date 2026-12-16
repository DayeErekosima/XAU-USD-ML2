-- ML Service Migration 002: Persisted statistical regime models (Step 7)
CREATE TABLE IF NOT EXISTS ml_regime_models (
  id bigserial PRIMARY KEY,
  timeframe text NOT NULL CHECK (timeframe IN ('15min', '1h')),
  version text NOT NULL,
  model_type text NOT NULL,
  train_start timestamptz NOT NULL,
  train_end timestamptz NOT NULL,
  params jsonb NOT NULL,
  state_labels jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (timeframe, version)
);
ALTER TABLE ml_regime_models ENABLE ROW LEVEL SECURITY;
