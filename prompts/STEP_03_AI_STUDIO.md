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

STEP 3 of 19 — LIVE DASHBOARD, OANDA REAL-TIME STREAM, WEBSOCKET & INTERACTIVE CHART
Steps 1-2 already exist and pass all 35 Vitest tests (including OANDA ingestion, 3-yr 15min + 10-yr 1d backfill, calendar, validation, and market endpoints).
Extend Steps 1-2 additively; do NOT rewrite or break any existing endpoints, types, or tests. Keep `"esbuild": "^0.28.0"` in package.json, and ensure `MarketCandlesRepository.insertCandlesIdempotent` uses batched `UNNEST` inserts (500 rows/chunk) for fast remote Postgres backfills.

1. CONFIG ADDITIONS (server/config/env.ts)
   - `OANDA_STREAM_ENABLED` (boolean string, default `false`)
   - `TWELVE_DATA_WS_ENABLED` (boolean string, default `false`)
   - `WS_PUSH_INTERVAL_MS` (int 500..30000, default `2000`)

2. UPSTREAM OANDA LIVE STREAM + GATEWAY WEBSOCKET SERVER (server/websocket/)
   Install `ws`, `@types/ws`, and `lightweight-charts` (current stable npm release).
   - Gateway WebSocket server mounted on the SAME HTTP server at path `/ws`:
     * On client connect: immediately send current `status` and `price` messages (from `market_snapshot` + `ingestionService`).
     * Broadcasts using the Constitution envelope `{ type, ts, data }`:
       - `price`: `{ price, bid, ask, spread, spread_is_assumed, forming_candle, previous_close, daily_change_abs, daily_change_pct, volume, volume_type, sessions, data_status, age_seconds, provider, provider_timestamp }`
       - `candle_closed`: `{ timeframe: '15min'|'1h'|'4h'|'1d', candle }` whenever a newly completed candle is persisted (also detects when a `:00` 1h, 4h, or 1d boundary just completed).
       - `status`: `{ data_status, market_open, sessions, next_open, next_close, active_provider, fallback_active }`
       - `heartbeat`: `{ server_time }` every 25s.
     * Supports client message `{"type":"resync","since":"<UTC>"}`: responds with any completed 15min candles since `<since>` (capped at 20) + latest `price` and `status`.
     * Ping/pong liveness check, terminate dead sockets, cap max concurrent connections (500), clean shutdown on SIGTERM.
     * Stateless-friendly: reads DB snapshot every `WS_PUSH_INTERVAL_MS` and broadcasts only on change, PLUS receives instant in-process emitter updates when OANDA streaming is active.
   - Free OANDA HTTP Pricing Stream (`server/websocket/oandaStream.ts`, enabled when `OANDA_STREAM_ENABLED=true` and OANDA credentials are configured and `NODE_ENV !== 'test'`):
     * Connects to `https://stream-fxpractice.oanda.com/v3/accounts/<OANDA_ACCOUNT_ID>/pricing/stream?instruments=XAU_USD` (or `stream-fxtrade.oanda.com` for `live`) with `Authorization: Bearer <OANDA_API_TOKEN>`.
     * Pure, unit-tested chunked NDJSON line parser handling `PRICE` and `HEARTBEAT` frames cleanly across partial TCP chunks.
     * On `PRICE`: updates live `bid`, `ask`, `mid`, `spread`, `spread_is_assumed=false`, updates the ephemeral forming 15m candle's `high/low/close` in memory, sets `data_status="LIVE"`, broadcasts `price` over `/ws` (throttled to max 4/sec), and flushes `market_snapshot` to Postgres every 2s.
     * On disconnect/error: exponential backoff reconnect (2s -> 30s) while seamlessly falling back to REST polling (`data_status="DELAYED"`). Redact tokens from all logs.

3. FRONTEND STREAMING HOOK (`src/hooks/useMarketStream.ts`)
   - Connects to `/ws` using `apiClient.getBaseUrl()` (derives `ws://` or `wss://` automatically, ready for Step 18 desktop app!).
   - Ignores unknown WS message types cleanly (forward compatibility).
   - Exponential backoff with jitter (1s -> 30s) on disconnect; resets on open.
   - After reconnect, re-syncs via REST (`/api/market/price` and `/api/market/candles?timeframe=15min&after=<lastCandle>`) so zero candles are missed.
   - After 3 consecutive WS failures, switches to 10s REST polling fallback while continuing background WS reconnect attempts; pauses polling when `document.hidden` and re-syncs on tab focus.
   - Computes server clock offset from `server_time` so countdown timers are immune to client clock skew.
   - Exposes `connectionState: 'CONNECTED' | 'RECONNECTING' | 'POLLING_FALLBACK' | 'OFFLINE'`.

4. DASHBOARD COMPONENTS (exact required component names under `src/components/`)
   - `DashboardPage`: clean institutional grid:
     * Top banner row (only when `STALE` amber, `UNAVAILABLE` red, `NOT_CONFIGURED` gold/blue with setup steps, or `MARKET_CLOSED` slate with next-open countdown).
     * Row 1: `GoldPriceCard` + `MarketStatus` + `CandleCountdown` + honest reserved `PrimaryPredictionSlot` ("Dual-Horizon AI Forecast (15m + 1H) — Planned Step 14", zero fake numbers).
     * Row 2: `CandlestickChart` (full width, min-height 420px desktop / 320px mobile).
     * Row 3: `HistoricalData` (full width table) + compact `SystemHealthCard`.
   - `GoldPriceCard`: large tabular Mid price with subtle green/red flash on tick; real Bid, Ask & Spread in USD (or explicit "Not provided on current plan" + `ASSUMED` badge on fallback); current forming 15m candle OHLC + volume (explicitly badged `"Tick Volume"` when `volume_type === 'tick'`, or `"Not provided by data source"` when `null`); previous candle close; NY-session daily change (`$ + %`); active trading sessions; last update timestamp (UTC + local) and live age in seconds.
   - `MarketStatus`: colour-coded `data_status` pill with plain-English tooltip/explanation, WS `connectionState` indicator, active provider badge (`OANDA` / `Twelve Data`), circuit state, stored 15m/1d candle counts, last success time.
   - `CandleCountdown`: dual server-clock-corrected countdowns showing **15-Minute Candle Close** (`mm:ss` + progress ring + current window e.g. `15:15–15:30 UTC`) AND **1-Hour Candle Close** (`mm:ss` + progress ring). When market is closed, displays `"Market Closed — Opens in Xh Ym"`.
   - `CandlestickChart`: built with `lightweight-charts` (follow the installed package's exact v4/v5 API cleanly—verify with `tsc --noEmit`!).
     * Loads last 500 completed candles via `/api/market/candles`, renders forming candle live on `price` events (distinguished visually), solidifies on `candle_closed`.
     * Timeframe switcher: **`15m`** (default) | **`1H`** | **`4H`** | **`1D`** (with subtitle `"Prediction Horizons: 15m & 1H · 4H/1D Context"`).
     * Renders tick-volume histogram at the bottom of the chart when `volume_type === 'tick'` (labelled `"Tick Vol"`).
     * Lazy-loads older candles when user scrolls near the left edge (`before=<earliest>`). Crosshair OHLCV + Spread legend bar. UTC / Local timezone toggle. Never fabricates or bridges weekend gaps.
     * Exposes a clean typed overlay ref/controller (`addPriceLine`, `removePriceLine`, `setMarkers`, `setOverlaySeries`) for Steps 6, 8, and 14.
   - `HistoricalData`: paginated table backed by `/api/market/history` (`15m` or `1d` switcher), date-range filter, highlighted gap rows, `spread_close` & `data_source` columns, and client-side CSV export of the real displayed rows.

5. DIAGNOSTICS, TESTS & DOCS
   - Extend `runDiagnosticsSelfTest` additively with `ws_loopback_handshake` (connects to local `/ws` if server listening, or verifies WS server readiness) and `snapshot_freshness`.
   - Add Vitest unit tests: OANDA NDJSON chunked stream parser (partial chunks, `PRICE`, `HEARTBEAT`, malformed lines), WS reconnect/fallback state machine, dual 15m/1H countdown math with clock skew, unknown WS message type ignored, `GoldPriceCard` live vs null/assumed rendering.
   - Update `API.md` (WebSocket `/ws` protocol & messages), `README.md`, `.env.example`, and `CHANGELOG.md` ("Step 3").
