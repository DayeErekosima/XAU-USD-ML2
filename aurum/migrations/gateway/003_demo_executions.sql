-- OANDA Practice (Demo) Auto-Execution Audit Table

CREATE TABLE IF NOT EXISTS demo_trade_executions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  prediction_id TEXT UNIQUE NOT NULL,
  symbol TEXT NOT NULL CHECK (symbol = 'XAU/USD'),
  direction TEXT NOT NULL CHECK (direction IN ('BUY', 'SELL')),
  units INTEGER NOT NULL,
  entry_price DOUBLE PRECISION NOT NULL,
  stop_loss DOUBLE PRECISION NOT NULL,
  take_profit DOUBLE PRECISION NOT NULL,
  risk_pct DOUBLE PRECISION NOT NULL,
  account_nav_before DOUBLE PRECISION,
  oanda_order_id TEXT,
  oanda_trade_id TEXT,
  status TEXT NOT NULL CHECK (status IN ('FILLED', 'SKIPPED', 'REJECTED', 'ERROR')),
  reason TEXT NOT NULL,
  raw_response JSONB,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_demo_trade_executions_created
  ON demo_trade_executions (created_at DESC);

ALTER TABLE demo_trade_executions ENABLE ROW LEVEL SECURITY;
