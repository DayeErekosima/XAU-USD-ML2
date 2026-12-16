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

STEP 2 of 19 — MARKET DATA ENGINE (OANDA PRIMARY + TWELVE DATA FALLBACK)
Step 1 already exists and passes all tests (server/config, server/database, migrations/gateway/001_market_core.sql, server/api, server/diagnostics, shared/contracts.ts).
Extend Step 1 additively; do NOT break any existing Step 1 tests, types, or routes.
(Housekeeping fix in package.json: update devDependencies `"esbuild"` from `"^0.25.0"` to `"^0.28.0"` so `npm install` resolves cleanly with Vite 8 without peer dependency conflicts.)

1. CONFIG ADDITIONS (server/config/env.ts)
   Add optional env vars with safe defaults:
   - TWELVE_DATA_PLAN ("free"|"grow"|"pro", default "free")
   - TWELVE_DATA_CREDITS_PER_MIN (optional int override), TWELVE_DATA_CREDITS_PER_DAY (optional int override)
   - SCHEDULER_MODE ("internal"|"external", default "internal")
   - POLL_INTERVAL_SECONDS (optional int; default 15 when active provider is oanda, 180 when twelvedata)
   - STALE_AFTER_SECONDS (optional int; default max(2 * effectivePollSeconds, 120))
   - ASSUMED_SPREAD_USD (number > 0, default 0.30)
   - BACKFILL_YEARS (int 1..10, default 3 for 15min; 1d backfills up to 10 years)

2. PROVIDER INTERFACE (server/market_data/provider.ts)
   Define MarketDataProvider {
     name: 'oanda' | 'twelvedata';
     isConfigured(): boolean;
     fetchCandles(opts: { timeframe: '15min' | '1d'; from?: Date; to?: Date; count?: number }): Promise<NormalizedCandleResult>;
     fetchLiveQuote(): Promise<LiveQuote>;
   }
   - OandaProvider (server/market_data/oanda.ts):
     * Base URL: https://api-fxpractice.oanda.com (OANDA_ENV=practice) or https://api-fxtrade.oanda.com (live).
       Header: Authorization: Bearer <OANDA_API_TOKEN>. Timeout 10s, retry up to 2 times on 429/5xx with backoff.
     * Instrument: OANDA_SYMBOL ("XAU_USD") -> normalised to SYMBOL ("XAU/USD").
     * fetchCandles: GET /v3/instruments/XAU_USD/candles with granularity=M15 (for 15min) or D (for 1d, alignmentTimezone=America/New_York, dailyAlignment=17), price=MBA.
       Note: OANDA does not allow `count` together with both `from` and `to`—handle parameter combinations cleanly per OANDA v20 spec (max count=5000).
       Use `mid` (o,h,l,c) for canonical OHLC; compute `spread_close = Math.max(0, Number(ask.c) - Number(bid.c))` when ask & bid exist;
       `volume = Number(c.volume)`, `volume_type = 'tick'`; respect OANDA's explicit `complete: boolean` flag (completed candles go to market_candles; forming candle updates market_snapshot).
     * fetchLiveQuote: GET /v3/accounts/<OANDA_ACCOUNT_ID>/pricing?instruments=XAU_USD -> bid = best closeoutBid/bids[0].price, ask = best closeoutAsk/asks[0].price,
       price = (bid + ask) / 2, spread = ask - bid, spread_is_assumed = false.
   - TwelveDataProvider (server/market_data/twelvedata.ts):
     * Base URL: https://api.twelvedata.com (/time_series, /price). IMPORTANT: check JSON body `status === "error"` even when HTTP status is 200!
     * Credit budget manager (server/market_data/budget.ts) persisted in `provider_usage` table (free plan: 8/min, 800/day; priority CANDLE_CLOSE > PRICE_POLL > BACKFILL; backfill only runs when >30% daily budget remains).
     * volume = null, volume_type = 'none', spread_close = null; live quote has bid = null, ask = null, spread = ASSUMED_SPREAD_USD, spread_is_assumed = true.
   - Failover & Circuit Breaker (server/market_data/manager.ts):
     * Uses MARKET_DATA_PROVIDER; after 5 consecutive failures opens circuit for 5 min. If MARKET_DATA_FALLBACK_PROVIDER is configured, automatically fails over,
       logs `PROVIDER_FAILOVER` in `data_quality_events`, and reports `active_provider` & `fallback_active` in `/api/market/status`. Redact all tokens in logs/errors.

3. TRADING CALENDAR & SESSIONS (server/market_data/calendar.ts)
   - DST-safe using `Intl.DateTimeFormat` with `timeZone: "America/New_York"` (zero unreliable hardcoded UTC offsets!):
     Gold open Sun 17:00 NY -> Fri 17:00 NY, daily break Mon-Thu 17:00-18:00 NY, configurable holidays list (`server/market_data/holidays.json`).
   - Functions: `isMarketOpen(t)`, `expectedSlots15m(from, to)`, `currentTradingDayOpen(t)` (most recent 17:00 NY open), `currentSessions(t)` (Sydney, Tokyo, London, New York + overlaps), `nextOpen(t)`, `nextClose(t)`.

4. DATA VALIDATION (server/data_validation/index.ts)
   - Pure unit-tested `validateCandle(c, now)`: symbol === 'XAU/USD', timeframe in ('15min','1d'), aligned UTC timestamp (:00/:15/:30/:45 for 15min; :00 minute/second for 1d),
     completed (`c.is_complete === true` and candle close time <= now), finite prices > 0, `high >= Math.max(open, close)`, `low <= Math.min(open, close)`, `high >= low`, `spread_close >= 0` when non-null.
   - Reject invalid rows into `data_quality_events` (`REJECTED_CANDLE`); flag >3% single-bar jumps as `SUSPECT_MOVE` without rejecting. Never fabricate or interpolate.

5. INGESTION, AGGREGATION & BACKFILL (server/market_data/ingestion.ts & aggregation.ts)
   - `insertCandles`: `INSERT INTO market_candles ... ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING`. If an existing row from the same provider differs in OHLC by >1e-4, log `REVISION` in `data_quality_events` without overwriting.
   - `runTick()` protected by a dedicated session/transaction `pg_try_advisory_lock`:
     * When market closed: update `market_snapshot` `data_status = 'MARKET_CLOSED'`.
     * Poll tick (every effective `POLL_INTERVAL_SECONDS`): fetch live quote + latest 3 M15 bars -> persist any completed bars, upsert `market_snapshot` (`last_price`, `bid`, `ask`, `spread`, `spread_is_assumed`, forming 15m candle OHLCV, `previous_close`, `data_status = 'DELAYED'`).
     * Candle-close tick: within 90s after `:00/:15/:30/:45` (15min) and `17:00 NY` (1d), ensure the newly closed candle is fetched and stored; if still missing after retries, log `STALE_DATA`.
     * `SCHEDULER_MODE=internal` runs an in-process timer every 15s (skip in `NODE_ENV=test` unless explicitly started); `POST /internal/cron/tick` (protected by `X-Cron-Secret` via `createCronAuthMiddleware`) triggers `runTick()` for external Cloud Scheduler.
   - Backfill (`POST /api/admin/backfill`, X-Admin-Token): walks backward in up to 5000-bar chunks to `BACKFILL_YEARS` (default 3 yrs for `15min`, 10 yrs for `1d`). With OANDA throttle politely (~3-4 req/sec so 3+ years finishes in ~15-30s); with Twelve Data respect credit budget. Track progress & cursor in `ingestion_runs` so `/api/market/status` shows live backfill progress %.
   - Gap detection & `POST /api/admin/gap-repair` (X-Admin-Token): compares `expectedSlots15m` against stored `market_candles` over recent window / requested range; logs deduplicated `MISSING_CANDLE` events; attempts one targeted provider fetch per gap; resolves filled gaps.
   - Higher-Timeframe Aggregation (`server/market_data/aggregation.ts`):
     * `1h` and `4h` candles are aggregated deterministically from stored `15min` candles on UTC-aligned buckets (`00:00`, `04:00`, `08:00`, `12:00`, `16:00`, `20:00` for 4h); only completed buckets (bucket end <= now) are returned as completed (`constituents` count & `partial: boolean` included).
     * `1d` candles are served from stored `timeframe='1d'` rows (with fallback aggregation from `15min` on 17:00 NY boundaries for any recent completed day not yet stored).

6. ENDPOINTS (replace the Step 1 501 stubs in server/api/routes.ts; also mount `/internal/cron/tick`)
   - `GET /api/market/price` -> `{ price, bid, ask, spread, bid_ask_available, spread_is_assumed, forming_candle, previous_close, daily_change_abs, daily_change_pct, sessions, provider, provider_timestamp, fetched_at, age_seconds, volume, volume_type }`
     (If provider is not configured, return `NOT_CONFIGURED` error or honest null snapshot with `meta.data_status = "NOT_CONFIGURED"`—never fake prices!)
   - `GET /api/market/candles?timeframe=15min|1h|4h|1d&limit=1..2000&before=<UTC>&after=<UTC>&include_forming=false`
   - `GET /api/market/history?timeframe=15min|1d&start=&end=&page_size=1..5000&cursor=` -> paginated completed candles + gaps in range + `next_cursor`.
   - `GET /api/market/status` -> `{ server_time, market_open, sessions, next_open, next_close, active_provider, fallback_active, data_status, poll_interval_effective_s, stale_after_s, last_success_at, last_error, consecutive_failures, circuit_state, credits, candles_15m:{count, earliest, latest}, candles_1d:{count, earliest, latest}, gaps:{last_24h, last_7d}, backfill:{state, progress_pct, candles_inserted, earliest_reached, error} }`
   - `GET /api/market/data-quality?limit=100&type=` -> recent `data_quality_events`.
   - `POST /api/admin/backfill` & `POST /api/admin/gap-repair` & `POST /api/admin/poll-now` (all require `X-Admin-Token`).
   - `POST /internal/cron/tick` (requires `X-Cron-Secret`).
   - Extend `GET /api/market/health` additively with `provider: { active, configured, circuit_state, last_success_at }`.
   - Any `symbol` query param other than `XAU/USD` continues to return `400 VALIDATION_ERROR`.

7. UI UPDATES (SettingsPage + Top Bar Status + Dashboard Preview)
   - Top bar global `data_status` pill now polls `/api/market/status` every 20s (WebSocket arrives in Step 3).
   - `SettingsPage`: add **Market Data Operations** panel showing active provider, live status, credits/requests today, `15m` & `1d` stored candle counts + date range, live Backfill progress bar + **Start / Resume Backfill** button, **Run Poll Now** button, **Repair Gaps** button (using the sessionStorage admin token), and a **Data Quality Events** table.
   - If neither OANDA nor Twelve Data is configured, display a clear setup guide and zero fabricated market numbers.

8. DIAGNOSTICS & TESTS & DOCS
   - Extend `runDiagnosticsSelfTest` additively (extend `SelfTestCheckName` union in `shared/contracts.ts`) with: `calendar_dst_sanity`, `htf_aggregation_sanity`, `active_provider_connectivity` (SKIPPED cleanly if provider credentials are unset; runs 1 minimal live check when configured), and `ingest_idempotency` (SKIPPED if DB or provider unset).
   - Add vitest unit & integration tests using recorded OANDA (`price=MBA`) and Twelve Data fixtures under `tests/fixtures/` (clearly marked test-only): OANDA & Twelve Data normalisation (incl. Twelve Data HTTP-200 error body), circuit-breaker failover, DST-safe NY Gold calendar across weekend/daily-break/DST, `validateCandle` rules, and `1h`/`4h` aggregation.
   - Update `API.md`, `README.md`, `.env.example`, and `CHANGELOG.md` ("Step 2").
