-- ML Service Migration 003: Experiments, Model Registry & Ensembles (Steps 10-13)
CREATE TABLE IF NOT EXISTS ml_experiments (
  id uuid PRIMARY KEY,
  horizon text NOT NULL CHECK (horizon IN ('15min', '1h', '1d')),
  kind text NOT NULL,
  feature_schema_hash text NOT NULL,
  config jsonb NOT NULL,
  metrics jsonb NOT NULL,
  baseline_comparison jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ml_models (
  id uuid PRIMARY KEY,
  horizon text NOT NULL CHECK (horizon IN ('15min', '1h', '1d')),
  model_key text NOT NULL CHECK (model_key IN ('lgbm', 'tcn_gru')),
  version text NOT NULL,
  status text NOT NULL CHECK (status IN ('NOT_TRAINED', 'TRAINING', 'TRAINED', 'STALE', 'SCHEMA_MISMATCH', 'FAILED')),
  feature_schema_hash text NOT NULL,
  train_start timestamptz NOT NULL,
  train_end timestamptz NOT NULL,
  val_start timestamptz NOT NULL,
  val_end timestamptz NOT NULL,
  oos_metrics jsonb NOT NULL,
  baseline_comparison jsonb NOT NULL,
  feature_importance jsonb NULL,
  artifact_uri text NOT NULL,
  artifact_sha256 text NOT NULL,
  is_champion boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ml_models_champ ON ml_models (horizon, model_key, is_champion);

CREATE TABLE IF NOT EXISTS ml_ensembles (
  id uuid PRIMARY KEY,
  horizon text NOT NULL CHECK (horizon IN ('15min', '1h', '1d')),
  version text NOT NULL,
  method text NOT NULL,
  members jsonb NOT NULL,
  conformal_q80_usd double precision NOT NULL,
  feature_schema_hash text NOT NULL,
  oos_metrics jsonb NOT NULL,
  is_champion boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_ml_ensembles_champ ON ml_ensembles (horizon, is_champion);

ALTER TABLE ml_experiments ENABLE ROW LEVEL SECURITY;
ALTER TABLE ml_models ENABLE ROW LEVEL SECURITY;
ALTER TABLE ml_ensembles ENABLE ROW LEVEL SECURITY;
