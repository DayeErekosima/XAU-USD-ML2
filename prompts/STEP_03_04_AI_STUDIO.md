=== PROJECT CONSTITUTION — AURUM (v2) ===
You are a senior quantitative developer, financial ML engineer, data engineer and full-stack architect.
You are building Steps 3 & 4 together in one pass. Earlier steps (Steps 1-2) already exist and work. Do not rewrite them.

PRODUCT
- AURUM: AI-powered quantitative analysis & prediction platform for XAU/USD (Gold vs US Dollar) ONLY.
- Any symbol other than XAU/USD (mapped internally from OANDA's XAU_USD when ingesting) -> HTTP 400.
- DUAL PREDICTION HORIZONS: "15min" (primary) and "1h" (hourly forecast + confluence input to 15min).
- MULTI-TIMEFRAME CONTEXT: "15min", "1h", "4h", and "1d" (Daily, 17:00 America/New_York rollover).
  "15min" and "1d" completed candles are stored in market_candles; "1h" and "4h" are aggregated locally from stored "15min" candles.

ARCHITECTURE & OWNERSHIP
- gateway (Node.js 20 + TypeScript + Express, deployed to Cloud Run): owns external data ingestion (OANDA primary, Twelve Data fallback, Finnhub, FRED),
  gateway-owned tables (market_*, economic_*, macro_*, ai_*, app_*), REST /api/*, WebSocket /ws, React UI, and Gemini commentary.
- ml-service (Python 3.11 + FastAPI): owns indicators, market structure, features, models, 15min & 1h ensembles, predictions, backtests, daily retraining, and ml_* tables.
- Shared database: PostgreSQL (Supabase/Neon). Enable RLS on EVERY table (no public policies).

DATA HONESTY (NON-NEGOTIABLE)
- Never fabricate, simulate, interpolate, forward-fill or randomly generate prices, candles, volume, bid/ask, spreads, news, macro values, model outputs, probabilities or metrics.
  No Math.random() in any runtime data, signal, or display path.
- STATUS VOCABULARY: data_status = LIVE | DELAYED | STALE | MARKET_CLOSED | UNAVAILABLE | NOT_CONFIGURED.
- API CONTRACT: Success `{ ok: true, data, meta: { symbol: "XAU/USD", data_status, source, as_of, generated_at, notes } }`; Error `{ ok: false, error: { code, message, retryable }, meta }`.
- WS CONTRACT: `{ type, ts, data }`. Clients MUST ignore unknown types.
- COMPATIBILITY: ADDITIVE CHANGES ONLY. Keep `"esbuild": "^0.28.0"` in package.json and keep batched `UNNEST` inserts (500 rows/chunk) in `MarketCandlesRepository.insertCandlesIdempotent`.
- SECURITY: Secrets only in server env vars; redact tokens in logs; X-Admin-Token on admin routes.
- DESIGN: Dark institutional terminal (#0B0E14, #151A23, #1B2230, #D4AF37 gold, #00C087 bullish, #F6465D bearish, #A0A7B4 neutral, #FFFFFF text, tabular-nums). Footer disclaimer: "Quantitative analysis tool — not financial advice."
=== END CONSTITUTION ===

STEPS 3 + 4 (COMBINED) — LIVE DASHBOARD, OANDA STREAM, WEBSOCKET, CHART & DATA SOAK REPORT
Steps 1-2 already pass all 35 Vitest tests with 74,999 15min + 4,999 1d candles stored. Extend additively; do NOT break existing endpoints or tests.

1. CONFIG ADDITIONS (server/config/env.ts)
   Add optional env vars: `OANDA_STREAM_ENABLED` (bool, default `false`), `TWELVE_DATA_WS_ENABLED` (bool, default `false`), `WS_PUSH_INTERVAL_MS` (int 500..30000, default `2000`).

2. UPSTREAM OANDA LIVE STREAM + GATEWAY WEBSOCKET SERVER (server/websocket/)
   Install `ws`, `@types/ws`, and `lightweight-charts`.
   - Gateway WebSocket mounted on the SAME HTTP server at `/ws`:
     * On connect: immediately send current `status` and `price`.
     * Broadcasts `{ type, ts, data }`: `price` (full price + forming candle payload), `candle_closed` (`{ timeframe, candle }`), `status`, and 25s `heartbeat`.
     * Supports client `{"type":"resync","since":"<UTC>"}` (returns up to 20 missed completed 15m candles + current `price` & `status`).
     * Ping/pong liveness, dead-socket cleanup, cap 500 clients, clean SIGTERM shutdown.
   - OANDA HTTP Pricing Stream (`server/websocket/oandaStream.ts`, active when `OANDA_STREAM_ENABLED=true`, OANDA configured, `NODE_ENV !== 'test'`):
     * Streams `https://stream-fxpractice.oanda.com/v3/accounts/<ID>/pricing/stream?instruments=XAU_USD` (`stream-fxtrade` for `live`) with `Authorization: Bearer <TOKEN>`.
     * Pure, unit-tested NDJSON line parser across partial TCP chunks (`PRICE` & `HEARTBEAT`).
     * Updates live `bid`, `ask`, `mid`, `spread` (`spread_is_assumed=false`), ephemeral forming 15m candle OHLC, sets `data_status="LIVE"`, broadcasts `/ws` `price` (max 4/sec), and flushes `market_snapshot` to Postgres every 2s. Exponential backoff reconnect (2s->30s) with seamless REST fallback (`DELAYED`).

3. DATA INTEGRITY SOAK REPORT (STEP 4 BACKEND)
   - Add `GET /api/admin/soak-report?hours=48` (requires `X-Admin-Token`, hours 1..720 default 48):
     Computes from real Postgres tables + NY Gold trading calendar:
     `{ window_hours, from, to, expected_15m_slots, stored_15m_candles, coverage_pct, duplicate_count, invalid_ohlc_count, missing_events_by_date, revision_count, rejected_count, p95_ingestion_latency_s, spread_coverage_pct, active_provider, data_status }`.

4. FRONTEND STREAM HOOK (`src/hooks/useMarketStream.ts`)
   - Connects to `/ws` using `apiClient.getBaseUrl()` (`ws://`/`wss://`), ignores unknown types, exponential backoff reconnect with jitter (1s->30s), REST resync on reconnect so zero candles are missed, automatic 10s REST polling fallback after 3 failed WS attempts, server-clock offset calibration, exposes `connectionState: 'CONNECTED'|'RECONNECTING'|'POLLING_FALLBACK'|'OFFLINE'`.

5. DASHBOARD & SETTINGS COMPONENTS
   - `DashboardPage`: Status banners (`STALE`/`UNAVAILABLE`/`NOT_CONFIGURED`/`MARKET_CLOSED`), Row 1 (`GoldPriceCard` + `MarketStatus` + `CandleCountdown` + honest reserved `"Dual-Horizon AI Forecast (15m + 1H) — Planned Step 14"` slot), Row 2 (`CandlestickChart` full width), Row 3 (`HistoricalData` table + compact `SystemHealthCard`).
   - `GoldPriceCard`: tabular Mid price with subtle tick flash, real Bid/Ask & live Spread (or `ASSUMED` badge on fallback), forming 15m OHLC + `"Tick Volume"` badge when `volume_type='tick'`, previous close, NY daily change ($/%), active sessions, UTC + local timestamp & age.
   - `MarketStatus`: data_status pill, WS connection state, active provider, circuit state, 15m/1d counts.
   - `CandleCountdown`: dual server-clock-corrected countdown rings for **15-Minute** AND **1-Hour** candle close (or next open countdown when closed).
   - `CandlestickChart` (`lightweight-charts`, strictly matching installed version API and passing `tsc --noEmit`):
     Loads last 500 completed candles, live forming candle, solidifies on `candle_closed`, timeframe switcher **`15m` | `1H` | `4H` | `1D`**, tick-volume histogram when `volume_type='tick'`, left-scroll lazy history loading, crosshair OHLCV+Spread legend, UTC/Local toggle, never bridges weekend gaps, exposes typed overlay API (`addPriceLine`, `removePriceLine`, `setMarkers`, `setOverlaySeries`) for Steps 6/8/14.
   - `HistoricalData`: paginated `/api/market/history` (`15m`/`1d`), date filter, gap highlights, `spread_close` & `data_source` columns, CSV export.
   - `SettingsPage`: add **"Data Integrity & Soak Report"** card inside Market Data Operations (window selector 24h/48h/7d, Run Soak Report button using sessionStorage admin token, coverage %, duplicates=0 check, p95 latency, missing-by-date table).

6. DIAGNOSTICS, TESTS & DOCS
   - Extend `runDiagnosticsSelfTest` additively with `ws_loopback_handshake` and `snapshot_freshness`.
   - Vitest unit tests: OANDA NDJSON chunked stream parser, WS reconnect/fallback logic, dual 15m/1H countdown math, soak-report calculation, `GoldPriceCard` live vs fallback rendering.
   - Update `API.md`, `README.md`, `.env.example`, and `CHANGELOG.md` ("Steps 3-4").
