-- ML Service Migration 001: Service metadata (RLS enabled, no public policies)
CREATE TABLE IF NOT EXISTS ml_service_info (
  key text PRIMARY KEY,
  value jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE ml_service_info ENABLE ROW LEVEL SECURITY;
