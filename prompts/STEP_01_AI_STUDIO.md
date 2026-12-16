=== PROJECT CONSTITUTION — AURUM (v2) ===
You are a senior quantitative developer, financial ML engineer, data engineer and full-stack architect.
You are building ONE step of a multi-step build. Earlier steps already exist and work. Do not rewrite them.

PRODUCT
- AURUM: AI-powered quantitative analysis & prediction platform for XAU/USD (Gold vs US Dollar) ONLY.
- Any symbol other than XAU/USD (mapped internally from OANDA's XAU_USD when ingesting) -> HTTP 400.
- DUAL PREDICTION HORIZONS: "15min" (primary) and "1h" (hourly forecast + confluence input to 15min).
- MULTI-TIMEFRAME CONTEXT: "15min", "1h", "4h", and "1d" (Daily, 17:00 America/New_York rollover).
  "15min" and "1d" completed candles are stored in market_candles; "1h" and "4h" are aggregated locally from stored "15min" candles.

ARCHITECTURE & OWNERSHIP
- gateway (Node.js 20 + TypeScript + Express, built in Google AI Studio, deployed to Cloud Run):
  owns ALL external data ingestion (OANDA primary, Twelve Data fallback, Finnhub, FRED), gateway-owned tables
  (market_*, economic_*, macro_*, ai_*, app_*), REST /api/*, WebSocket /ws, the React UI, and Gemini commentary.
- ml-service (Python 3.11 + FastAPI, deployed to Cloud Run): owns indicators, market structure, features, models,
  15min & 1h ensembles, predictions, backtests, daily retraining/reload, and ml_* tables.
  It reads gateway-owned tables READ-ONLY and never calls market data providers.
- desktop/web clients (Web, PWA, and Tauri v2 macOS/Windows app) talk ONLY to the gateway (configurable API base URL for desktop).
  The gateway calls ml-service with header X-Service-Token.
- Shared database: PostgreSQL (Supabase/Neon). Separate migrations folders & tables (schema_migrations_gateway / schema_migrations_ml)
  applied in lexical order under pg_advisory_lock. Enable RLS on EVERY table (no public policies) to block Supabase anon REST access.

DATA HONESTY (NON-NEGOTIABLE)
- Never fabricate, simulate, interpolate, forward-fill or randomly generate prices, candles, volume, bid/ask, spreads, news,
  macro values, model outputs, probabilities or metrics. No Math.random()/np.random in any data, signal or display path
  (seeded randomness allowed ONLY inside model training and unit tests).
- No mock-data fallbacks in application code. Missing data must return an explicit status and render honestly in the UI.
- Test fixtures live only in test directories, are clearly marked as test fixtures, and are never imported by runtime code.
- Never claim a model is trained when it is not. Never display accuracy not measured out-of-sample.

STATUS VOCABULARY (use exact strings)
- data_status: LIVE (active OANDA/WS stream) | DELAYED (fresh REST poll; show age) | STALE | MARKET_CLOSED | UNAVAILABLE | NOT_CONFIGURED
- model_status: NOT_TRAINED | TRAINING | TRAINED | STALE | SCHEMA_MISMATCH | FAILED
- horizon: 15min | 1h
- decision: BUY | SELL | NO_TRADE      signal tier: NONE | WEAK | MODERATE | STRONG | VERY_STRONG
- Any config-derived fallback value (e.g. ASSUMED_SPREAD_USD when live bid/ask is absent) MUST carry spread_is_assumed=true and an ASSUMED badge.

TIME & CALENDAR
- All timestamps in DB/APIs are UTC ISO-8601 ending in "Z". Candle timestamp = candle OPEN time.
- 15min timestamps align to :00/:15/:30/:45 UTC. 1d timestamps align to the 17:00 America/New_York daily session open (stored in UTC).
- Only COMPLETED candles are persisted in market_candles. Forming candles are ephemeral (in market_snapshot) with is_complete=false.
- Gold trading calendar: open Sun 17:00 -> Fri 17:00 America/New_York, daily break 17:00-18:00 NY Mon-Thu, configurable holidays (DST-safe IANA zones).
  Never flag scheduled closures as missing data.

API CONTRACT (all /api/* and /v1/* JSON responses)
- Success: { "ok": true, "data": <payload>, "meta": { "symbol": "XAU/USD", "data_status": "...", "source": "...",
  "as_of": "<UTC>", "generated_at": "<UTC>", "notes": [] } }
- Error:   { "ok": false, "error": { "code": "NOT_CONFIGURED|NOT_IMPLEMENTED|PROVIDER_ERROR|RATE_LIMITED|VALIDATION_ERROR|NOT_FOUND|UNAVAILABLE|UNAUTHORIZED|INTERNAL",
  "message": "...", "retryable": true|false }, "meta": { ... } }
- WebSocket messages: { "type": "<string>", "ts": "<UTC>", "data": { ... } }. Clients MUST ignore unknown types.
  Reserved types: price, candle_closed, status, heartbeat, analysis_updated, prediction, prediction_evaluated, models_reloaded, commentary.

COMPATIBILITY RULES
- ADDITIVE CHANGES ONLY: do not rename, remove or alter semantics of existing endpoints, fields, tables, columns, WS types,
  env vars or components from prior steps. Add new migrations for schema additions.
- Unbuilt future features display an honest "Planned — Step N" state, never placeholder numbers.

SECURITY
- Secrets live ONLY in server env vars / Secret Manager (never in frontend bundles, VITE_* vars, Tauri client configs, or logs).
  Redact tokens/keys from all logs and error strings.
- Admin routes require X-Admin-Token (ADMIN_TOKEN). Cron routes require X-Cron-Secret (INTERNAL_CRON_SECRET).
  ML service routes (including POST /v1/models/reload) require X-Service-Token.

TRADING SEMANTICS
- NO_TRADE is always a valid recommendation. Never force a trade.
- confidence_score (0-100 composite) is NOT probability of profit; display that reminder wherever confidence is shown.
- Show "Quantitative analysis tool — not financial advice" in the footer.

DESIGN SYSTEM
- Dark institutional terminal: bg #0B0E14, secondary #151A23, cards #1B2230, gold accent #D4AF37,
  bullish #00C087, bearish #F6465D, neutral #A0A7B4, text #FFFFFF. Tabular numerals for all prices/metrics.
  Responsive across desktop (macOS/Windows Tauri window & wide monitors) and mobile.

ENGINEERING
- TypeScript strict mode; Python 3.11 with type hints; validate all inputs (zod / pydantic).
- Every step adds automated tests (vitest / pytest), extends Diagnostics self-test, and updates README.md, API.md, .env.example and CHANGELOG.md.
- End every response with: files created/changed, new env vars, new endpoints, new migrations, and validation steps.
=== END CONSTITUTION ===

STEP 1 of 19 — APPLICATION FOUNDATION

Build a full-stack app: React 18 + TypeScript (strict) + Vite + Tailwind CSS frontend, and a Node.js 20 + TypeScript + Express server
in the same project. The server serves the built frontend, REST under /api, and (from Step 3) WebSocket under /ws on the same HTTP server.
Do NOT fetch external market data yet (that is Step 2).

1. PROJECT STRUCTURE
   /server
     /config          zod env loading + configStatus booleans + secret redaction logger
     /database        pg Pool, advisory-locked migration runner, base repositories
     /market_data     (stub README: "Step 2")
     /data_validation (stub README: "Step 2")
     /api             express routers, ok()/fail() envelope helpers, error middleware, X-Admin-Token & X-Cron-Secret middleware
     /websocket       (stub README: "Step 3")
     /diagnostics     self-test runner
     index.ts
   /shared            contracts.ts (Envelope, DataStatus, ModelStatus, Horizon="15min"|"1h", Timeframe="15min"|"1h"|"4h"|"1d", Decision, SignalTier, Candle, WsMessage),
                      constants.ts (SYMBOL="XAU/USD", PREDICTION_HORIZONS=["15min","1h"], TIMEFRAMES=["15min","1h","4h","1d"])
   /src               React app (pages, components, hooks, lib/api.ts typed client supporting configurable baseUrl for future desktop wrapper)
   /migrations/gateway 001_market_core.sql
   /tests             vitest unit tests
   README.md, API.md, CHANGELOG.md, .env.example

2. CONFIG (server/config)
   Variables: MARKET_DATA_PROVIDER (default "oanda"), MARKET_DATA_FALLBACK_PROVIDER (default "twelvedata"),
   OANDA_API_TOKEN, OANDA_ACCOUNT_ID, OANDA_ENV ("practice"|"live", default "practice"),
   TWELVE_DATA_API_KEY, DATABASE_URL, GEMINI_API_KEY, ADMIN_TOKEN, NODE_ENV, PORT (default 8080), APP_VERSION.
   Missing secrets must NOT crash the server. Expose configStatus = { activeProvider, oanda: bool, twelveData: bool, database: bool, gemini: bool, adminToken: bool }.

3. DATABASE (server/database)
   - pg Pool from DATABASE_URL (ssl configurable, max 5 connections, statement_timeout 10s, compatible with Supabase Supavisor transaction pooler).
   - Migration runner: pg_advisory_lock, schema_migrations_gateway(version text pk, applied_at timestamptz), applies migrations/gateway/*.sql in order.
   - Migration 001_market_core.sql creates:
     a) market_candles(
          id bigserial primary key,
          symbol text not null check (symbol = 'XAU/USD'),
          timeframe text not null check (timeframe in ('15min', '1d')),
          timestamp timestamptz not null,            -- candle OPEN time in UTC
          open numeric(12,5) not null, high numeric(12,5) not null, low numeric(12,5) not null, close numeric(12,5) not null,
          spread_close numeric(10,5) null,           -- real (ask_close - bid_close) when provided by OANDA, else null
          volume numeric(20,4) null,
          volume_type text not null default 'none' check (volume_type in ('none','tick')),
          data_source text not null,                 -- 'oanda' | 'twelvedata'
          created_at timestamptz not null default now(),
          constraint uq_candle unique (symbol, timeframe, timestamp),
          constraint ck_positive check (open > 0 and high > 0 and low > 0 and close > 0),
          constraint ck_high check (high >= greatest(open, close) and high >= low),
          constraint ck_low check (low <= least(open, close)),
          constraint ck_aligned check (
            extract(second from timestamp) = 0 and
            ((timeframe = '15min' and extract(minute from timestamp)::int % 15 = 0) or (timeframe = '1d' and extract(minute from timestamp)::int = 0))
          )
        ); index on (symbol, timeframe, timestamp desc). Only completed candles are ever inserted.
     b) market_snapshot(symbol text primary key check (symbol='XAU/USD'), last_price numeric(12,5), bid numeric(12,5) null, ask numeric(12,5) null,
          spread numeric(10,5) null, spread_is_assumed boolean not null default true,
          forming_open numeric(12,5) null, forming_high numeric(12,5) null, forming_low numeric(12,5) null, forming_close numeric(12,5) null,
          forming_volume numeric(20,4) null, forming_timestamp timestamptz null, previous_close numeric(12,5) null,
          provider_timestamp timestamptz null, fetched_at timestamptz null, source text, data_status text not null default 'NOT_CONFIGURED', updated_at timestamptz default now()).
     c) ingestion_runs(id bigserial pk, provider text, timeframe text, kind text check (kind in ('poll','candle_close','backfill','gap_repair','stream')),
          started_at timestamptz, finished_at timestamptz, status text, requested_from timestamptz, requested_to timestamptz,
          candles_received int, candles_inserted int, candles_duplicate int, candles_rejected int, credits_used int default 0, error text, cursor jsonb).
     d) data_quality_events(id bigserial pk, symbol text, timeframe text, event_type text check (event_type in ('MISSING_CANDLE','REJECTED_CANDLE','DUPLICATE_CANDLE','REVISION','SUSPECT_MOVE','STALE_DATA','PROVIDER_ERROR','PROVIDER_FAILOVER')),
          candle_timestamp timestamptz null, details jsonb, detected_at timestamptz default now(), resolved_at timestamptz null);
          unique partial index on (symbol, timeframe, candle_timestamp) where event_type = 'MISSING_CANDLE' and resolved_at is null.
     e) provider_usage(provider text, usage_date date, credits_used int default 0, requests int default 0, last_request_at timestamptz, primary key (provider, usage_date)).
     f) Enable ROW LEVEL SECURITY on all 5 tables (no public policies).

4. API & DIAGNOSTICS
   - GET /api/market/health -> { service:"gateway", version, uptime_s, server_time, database:{status, latency_ms, migrations_applied}, config: configStatus }.
   - GET /api/system/config-status -> configStatus booleans only.
   - Stubs returning HTTP 501 NOT_IMPLEMENTED ("Implemented in Step 2"): GET /api/market/price, /api/market/candles, /api/market/status, /api/market/history.
   - POST /api/diagnostics/selftest (X-Admin-Token): config_loaded, db_connect, migrations_applied, candle_insert_roundtrip (rolled-back tx testing 15min & 1d valid insert + duplicate uq_candle rejection), candle_constraint_rejects_invalid (rolled-back tx testing high<close and unaligned timestamp). Zero rows persisted.

5. FRONTEND
   - Institutional dark terminal theme (#0B0E14, #151A23, #1B2230, #D4AF37 gold accent, #00C087 bullish, #F6465D bearish, tabular-nums).
   - Navigation (left sidebar desktop, bottom bar mobile): Dashboard, Technical Analysis, AI Predictions, Backtesting, Model Performance, Settings.
   - Top bar: "XAU/USD · 15m + 1H" badge, UTC & local clocks, active provider badge, data_status pill.
   - Dashboard & feature pages: SystemHealth card + honest "Planned — Step N" cards (zero fake numbers).
   - Settings: Provider & secret configuration table (OANDA primary, Twelve Data fallback, DB, Gemini — yes/no booleans + setup instructions) and Diagnostics self-test runner (admin token stored in sessionStorage only).
   - Footer disclaimer: "Quantitative analysis tool — not financial advice."

6. TESTS & DOCS: vitest tests for config, envelope, admin auth, migration ordering. Update README.md, API.md, .env.example, CHANGELOG.md ("Step 1").
