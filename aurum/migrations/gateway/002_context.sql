-- AURUM Gateway Migration 002: Economic Calendar & Macro Context Tables
-- Executed under pg_advisory_lock in lexical order.
-- Row Level Security (RLS) is enabled on EVERY table with ZERO public policies
-- to block anonymous Supabase REST access.

CREATE TABLE IF NOT EXISTS economic_events (
  id                BIGSERIAL PRIMARY KEY,
  provider          TEXT NOT NULL,
  provider_event_id TEXT NULL,
  country           TEXT NOT NULL,
  event             TEXT NOT NULL,
  category          TEXT NOT NULL,
  impact            TEXT NOT NULL CHECK (impact IN ('low', 'medium', 'high', 'unknown')),
  scheduled_at      TIMESTAMPTZ NOT NULL,
  actual            NUMERIC NULL,
  forecast          NUMERIC NULL,
  previous          NUMERIC NULL,
  unit              TEXT NULL,
  fetched_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  CONSTRAINT uq_economic_events UNIQUE (provider, country, event, scheduled_at)
);

CREATE INDEX IF NOT EXISTS idx_economic_events_scheduled
  ON economic_events (scheduled_at DESC);

CREATE INDEX IF NOT EXISTS idx_economic_events_impact_scheduled
  ON economic_events (impact, scheduled_at DESC);

CREATE TABLE IF NOT EXISTS macro_observations (
  series_id         TEXT NOT NULL,
  observation_date  DATE NOT NULL,
  value             NUMERIC NULL,
  available_at      TIMESTAMPTZ NOT NULL,
  source            TEXT NOT NULL,
  fetched_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (series_id, observation_date)
);

CREATE INDEX IF NOT EXISTS idx_macro_observations_available
  ON macro_observations (series_id, available_at DESC);

-- Block anonymous Supabase REST access: enable RLS with zero public policies
ALTER TABLE economic_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE macro_observations ENABLE ROW LEVEL SECURITY;
