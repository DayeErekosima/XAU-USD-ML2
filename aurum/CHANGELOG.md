# Changelog

All notable changes to AURUM follow additive, step-by-step milestones.

## Steps 6, 8 & 9 — ML Client, Technical & Structure UI, Macro/News Context & Terminal Sidebar Layout (2026-12-15)

### Added
- **Config Extensions (`server/config/env.ts`, `.env.example`)**: Added `ML_SERVICE_URL` (default `http://localhost:8001`), `ML_SERVICE_TOKEN`, `FINNHUB_API_KEY`, `FRED_API_KEY`, `EVENT_RISK_BEFORE_MIN` (default `30`), and `EVENT_RISK_AFTER_MIN` (default `30`), exposed boolean `mlService`, `finnhub`, `fred` flags in `configStatus`, and registered all new tokens in secret log redaction.
- **PostgreSQL Migration `migrations/gateway/002_context.sql`**: Added `economic_events` and `macro_observations` with unique constraints, indexes, and Row Level Security enabled (zero public policies).
- **Gateway ML Client & Analysis Proxies (`server/ml_client/index.ts`, `server/api/routes.ts`)**:
  - Built `MlServiceClient` with `X-Service-Token`, 8s timeout, 5-failure/60s circuit breaker, strict Zod validation, and `(endpoint, timeframe, latest_candle_ts)` in-memory cache.
  - Mounted all 10 ML proxy endpoints (`GET /api/ml/health`, `/api/analysis/indicators/latest`, `/series`, `/catalog`, `/snapshot`, `/patterns`, `/levels`, `/structure`, `/regime`, `/mtf`) with `XAU/USD` symbol validation and clean `NOT_CONFIGURED`/`UNAVAILABLE` degradation.
  - Extended `GET /api/market/health` additively with `ml_service: { configured, status, latency_ms }`.
  - Added `/ws` `analysis_updated` broadcast after newly closed candles are persisted (clearing ML cache and triggering live UI refresh).
- **Macro & Economic Context Services (`server/context/`)**:
  - Added `finnhub.ts` (US + G7 high-impact Gold driver parser, adaptive 60m/5m cadence, graceful 401/403 `UNAVAILABLE` plan handling, deterministic `±30m` event-risk computation) and `fred.ts` (`DFII10`, `DGS10`, `DTWEXBGS` explicitly labelled Trade-Weighted Broad USD not intraday DXY, `T10YIE`, conservative `available_at` anti-lookahead timestamping).
  - Integrated low-priority `contextService.runBackgroundTick()` into `MarketIngestionService` so OANDA ingestion is never delayed.
  - Mounted `GET /api/context/event-risk`, `/calendar`, `/macro`, and `/status`.
- **Deterministic Indicator Rules (`shared/indicatorRules.ts`)**: Added pure plain-English rule evaluators for Trend, Momentum, Volatility, and Tick Volume (explicitly disabled when `volume_type === 'none'`).
- **Diagnostics Self-Test (`server/diagnostics/selftest.ts`)**: Extended additively from 11 to 15 checks with `ml_service_reachable`, `finnhub_status`, `fred_status`, and `event_risk_computes`.
- **Institutional 2-Column Terminal & Technical Analysis UI (`src/`)**:
  - Upgraded `DashboardPage` to a 2-column institutional layout (`CandlestickChart` with integrated live header bar, `Rescan` button, subtle real `EMA 9`, and null-safe Step 14 `forecastOverlay` renderer + sticky right-hand `AnalysisSidebar` with honest `Model Not Trained` ML slots, live RSI, 4 real computed reasoning factor bars, Market Regime & R:R, dual countdown, and amber Event-Risk lockout banner).
  - Replaced `TechnicalAnalysisPage` stub with full 4-TF Institutional Matrix (`15m | 1H | 4H | 1D Daily`), deterministic indicator tables, swings/BOS/CHoCH, clickable candlestick patterns (jumping to Dashboard chart), S/R + PDH/PDL + Supply/Demand zones, Market Regime timeline strip, FRED 60-day Recharts sparklines, and Finnhub Economic Calendar.
  - Updated `SettingsPage` provider table with ML Service, Finnhub, and FRED rows.
- **Tests & Docs (`tests/`, `API.md`, `README.md`)**: Added Vitest suites for `ml_client`, Finnhub/FRED parsers & event-risk boundaries, `indicatorRules`, `AnalysisSidebar` honest `NOT_TRAINED` rendering, and updated `config.test.ts` & `api.test.ts` (all 15 self-test checks).

## Steps 3–4 — Live Dashboard, OANDA Stream, WebSocket, Chart & Data Soak Report (2026-12-15)

### Added
- **Config Extensions (`server/config/env.ts`, `.env.example`)**: Added `OANDA_STREAM_ENABLED` (default `false`), `TWELVE_DATA_WS_ENABLED` (default `false`), and `WS_PUSH_INTERVAL_MS` (`500..30000`, default `2000`).
- **Gateway WebSocket Server (`server/websocket/gatewayWs.ts`)**: Mounted `/ws` on the shared HTTP server with 500-client cap, immediate `status` + `price` push on connect, typed `{ type, ts, data }` broadcasts (`price`, `candle_closed`, `status`, `heartbeat`), `{"type":"resync","since":"<UTC>"}` replay (up to 20 missed 15m candles), 25s ping/pong liveness cleanup, and clean `SIGTERM` shutdown.
- **OANDA HTTP Pricing Stream (`server/websocket/oandaStream.ts`)**: Added chunk-safe NDJSON parser (`NdjsonLineParser`) and `OandaPricingStream` client updating live `bid`/`ask`/`mid`/`spread`, ephemeral forming 15m OHLC, throttled `/ws` broadcasts (max 4/sec), 2s `market_snapshot` DB flushes, and exponential backoff reconnect (2s -> 30s) with seamless REST fallback (`DELAYED`).
- **Data Integrity Soak Report (`server/market_data/soakReport.ts`, `GET /api/admin/soak-report`)**: Added `X-Admin-Token`-protected soak report auditing expected vs stored 15m slots, coverage %, duplicate count, invalid OHLC count, missing events by UTC date, revisions/rejections, p95 ingestion latency, and spread coverage %.
- **Batched DB Inserts (`server/database/repositories.ts`)**: Upgraded `MarketCandlesRepository.insertCandlesIdempotent` to batched 500-row `UNNEST` inserts with batched revision comparison.
- **Diagnostics Extensions (`server/diagnostics/selftest.ts`)**: Extended `POST /api/diagnostics/selftest` additively to 11 checks with `ws_loopback_handshake` and `snapshot_freshness`.
- **Frontend Live Stream & Terminal UI (`src/`)**:
  - Added `useMarketStream`, `wsReconnect.ts`, and `countdown.ts` (server-clock offset calibration, reconnect resync, 3-failure 10s REST polling fallback, zero `Math.random()`).
  - Built `GoldPriceCard`, `MarketStatusCard`, dual 15m/1H `CandleCountdown`, TradingView `lightweight-charts` v5 `CandlestickChart` (`15m`/`1H`/`4H`/`1D`, forming bar updates, lazy scroll history, crosshair OHLCV+Spread legend, UTC/Local toggle, typed overlay handle), and `HistoricalDataTable` (paginated ledger + formula-safe CSV export).
  - Added **Data Integrity & Soak Report** (`24h`/`48h`/`7d`) inside Settings -> Market Data Operations.
- **Tests & Docs (`tests/`, `API.md`, `README.md`)**: Added Vitest suites for OANDA NDJSON stream parsing, WS reconnect/fallback logic, dual 15m/1H countdown math, soak-report calculation, `GoldPriceCard` live vs fallback rendering, `/api/admin/soak-report`, live `/ws` handshake + resync, and all 11 self-test checks.

## Step 2 — Market Data Engine (OANDA Primary + Twelve Data Fallback) (2026-12-15)

### Added
- **Config Extensions (`server/config/env.ts`)**: `TWELVE_DATA_PLAN`, `TWELVE_DATA_CREDITS_PER_MIN`, `TWELVE_DATA_CREDITS_PER_DAY`, `SCHEDULER_MODE`, `POLL_INTERVAL_SECONDS`, `STALE_AFTER_SECONDS`, `ASSUMED_SPREAD_USD`, and `BACKFILL_YEARS`, plus `getEffectivePollSeconds` and `getEffectiveStaleAfterSeconds`.
- **Market Data Providers (`server/market_data/`)**:
  - `OandaProvider` (`oanda.ts`): OANDA v20 `XAU_USD` (`price=MBA`) candles (`M15`, `D` aligned to 17:00 NY) + live bid/ask pricing with 10s timeout and deterministic retries on 429/5xx.
  - `TwelveDataProvider` (`twelvedata.ts`): Twelve Data fallback detecting HTTP-200 JSON error bodies, honoring credit budgets, and flagging `ASSUMED_SPREAD_USD` with `spread_is_assumed=true`.
  - `CreditBudgetManager` (`budget.ts`): Per-minute & daily credit quota enforcement persisted in `provider_usage` with `CANDLE_CLOSE > PRICE_POLL > BACKFILL` priority and `>30%` daily reserve gate for backfill.
  - `MarketDataManager` (`manager.ts`): 5-failure / 5-minute circuit breaker with automatic failover and `PROVIDER_FAILOVER` / `PROVIDER_ERROR` logging.
- **DST-Safe Trading Calendar (`server/market_data/calendar.ts`, `holidays.json`)**: `Intl.DateTimeFormat` (`America/New_York`) gold trading hours, daily 17:00–18:00 NY break, holidays, global session overlaps, `expectedSlots15m`, `nextOpen`, and `nextClose`.
- **Data Validation (`server/data_validation/index.ts`)**: Pure `validateCandle()` rejecting invalid/unaligned/incomplete bars into `REJECTED_CANDLE` and flagging `>3%` jumps as `SUSPECT_MOVE`.
- **Ingestion, Aggregation, Backfill & Gap Repair (`server/market_data/ingestion.ts`, `aggregation.ts`)**: Advisory-locked `runTick()`, internal 15s scheduler + `POST /internal/cron/tick`, `1h`/`4h`/`1d` fallback aggregation, backward chunked backfill tracked in `ingestion_runs`, and gap detection/repair.
- **API Endpoints (`server/api/routes.ts`, `server/index.ts`)**: Implemented `GET /api/market/price`, `/candles`, `/history`, `/status`, `/data-quality`; added `POST /api/admin/backfill`, `/gap-repair`, `/poll-now`, and `POST /internal/cron/tick`; extended `/api/market/health` with `provider` summary.
- **Diagnostics & UI**: Added 4 Step 2 self-test checks (`calendar_dst_sanity`, `htf_aggregation_sanity`, `active_provider_connectivity`, `ingest_idempotency`); added 20s status polling, Dashboard XAU/USD Market Feed panel, Settings Market Data Operations controls, and Data Quality Events table.
- **Tests & Housekeeping**: Updated `esbuild` devDependency to `^0.28.0` in `package.json`; added recorded OANDA & Twelve Data test fixtures under `tests/fixtures/` and Vitest suites for calendar, validation, providers/failover, aggregation, and Step 2 API routes.

## Step 1 — Application Foundation (2026-12-15)

### Added
- **Shared Contracts (`shared/`)**: Canonical `XAU/USD` constants, `15min`/`1h` horizons, `15min`/`1h`/`4h`/`1d` timeframes, API envelope types, status vocabularies, candle contract, and WebSocket message contract.
- **Gateway Server (`server/`)**:
  - Zod-validated environment configuration (`server/config`) with graceful unconfigured startup, boolean `configStatus`, and secret-redacting structured logger.
  - PostgreSQL `pg` connection pool (`max: 5`, `statement_timeout: 10s`, Supabase Supavisor SSL compatibility), advisory-locked lexical migration runner (`schema_migrations_gateway`), and parameterized base repositories.
  - Migration `migrations/gateway/001_market_core.sql` creating `market_candles`, `market_snapshot`, `ingestion_runs`, `data_quality_events`, and `provider_usage` with OHLC/UTC alignment check constraints, partial unique index, and Row Level Security enabled (no public policies).
  - Express REST API (`/api/market/health`, `/api/system/config-status`, Step 2 `501 NOT_IMPLEMENTED` stubs with `XAU/USD` symbol validation, and `X-Admin-Token`-protected `POST /api/diagnostics/selftest` running rolled-back transactional constraint checks).
- **Terminal Frontend (`src/`)**: Institutional dark terminal UI, live clocks, `SystemHealthCard`, honest `"Planned — Step N"` cards, configurable Gateway URL, Provider Readiness table, and Diagnostics runner.
- **Tests & Docs (`tests/`)**: Vitest suite for config/redaction, API envelopes/symbol guard, admin/cron auth middleware, lexical migration ordering, and gateway HTTP integration.
