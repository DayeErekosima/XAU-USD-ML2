=== PROJECT CONSTITUTION — AURUM (v2) ===
You are a senior quantitative developer, financial ML engineer, data engineer and full-stack architect.
You are building Steps 6, 8, and 9 together in ONE gateway pass (Steps 5 and 7 are built in the separate Python `ml-service`).
Earlier steps (Steps 1-4) already exist and work. Do not rewrite or break them.

PRODUCT
- AURUM: AI-powered quantitative analysis & prediction platform for XAU/USD (Gold vs US Dollar) ONLY.
- Any symbol other than XAU/USD -> HTTP 400.
- DUAL PREDICTION HORIZONS: "15min" (primary) and "1h" (hourly forecast + confluence input to 15min).
- MULTI-TIMEFRAME CONTEXT: "15min", "1h", "4h", and "1d" (Daily, 17:00 America/New_York rollover).

ARCHITECTURE & OWNERSHIP
- gateway (Node.js 20 + TypeScript + Express): owns external ingestion (OANDA, Twelve Data, Finnhub, FRED), gateway tables, REST /api/*, WebSocket /ws, React UI, and Gemini commentary.
- ml-service (Python 3.11 + FastAPI at ML_SERVICE_URL, auth header X-Service-Token): owns indicators, patterns, swings, S/R zones, 4-TF alignment, regimes, and (Steps 10-16) ML predictions/backtests.
- Browser talks ONLY to gateway (never directly to ml-service, Finnhub, or FRED).
- PostgreSQL (Supabase/Neon): add NEW numbered SQL migration files only (`migrations/gateway/002_context.sql`). Enable RLS on EVERY new table (no public policies).

DATA HONESTY (NON-NEGOTIABLE)
- Never fabricate, simulate, interpolate, or randomly generate prices, indicators, macro values, news, SL/TP levels, target prices, confidence scores, or factor weights. Zero Math.random() anywhere in runtime code.
- If ml-service, Finnhub, or FRED is not configured/offline, show explicit `NOT_CONFIGURED` / `UNAVAILABLE` states.
- Until Step 14 trains and registers live ML models, the ML Signal Bias, Confidence Bar, Target Level, TP/SL chart lines, and Purple ML Path Cone MUST render in an honest `MODEL_NOT_TRAINED (Step 14)` state (no placeholder prices or fake cones!), while still wiring the exact typed props/renderer so Step 14 lights them up immediately with real predictions.
- COMPATIBILITY: ADDITIVE CHANGES ONLY. Keep `"esbuild": "^0.28.0"` in package.json and keep batched `UNNEST` inserts in `MarketCandlesRepository.insertCandlesIdempotent`.
- DESIGN: Dark institutional terminal (#0B0E14, #151A23, #1B2230, #D4AF37 gold, #00C087 bullish, #F6465D bearish, #A0A7B4 neutral, #FFFFFF text, tabular-nums). Footer disclaimer: "Quantitative analysis tool — not financial advice."
=== END CONSTITUTION ===

STEPS 6 + 8 + 9 (COMBINED GATEWAY PASS) — ML CLIENT, TECHNICAL & STRUCTURE UI, MACRO/NEWS CONTEXT & TERMINAL SIDEBAR LAYOUT

1. CONFIG ADDITIONS (server/config/env.ts)
   Add optional env vars:
   - `ML_SERVICE_URL` (default `http://localhost:8001`), `ML_SERVICE_TOKEN`
   - `FINNHUB_API_KEY`, `FRED_API_KEY`
   - `EVENT_RISK_BEFORE_MIN` (int, default `30`), `EVENT_RISK_AFTER_MIN` (int, default `30`)
   Expose `mlService`, `finnhub`, `fred` booleans in `configStatus` (never expose values).

2. GATEWAY ML CLIENT & ANALYSIS PROXIES (STEP 6 + STEP 8 BACKEND)
   - `server/ml_client/index.ts`: typed zod-validated HTTP client sending `X-Service-Token: ML_SERVICE_TOKEN`, 8s timeout, circuit breaker (5 failures -> open 60s), in-memory cache keyed by `(endpoint, timeframe, latest_candle_ts)`. Returns `NOT_CONFIGURED` if URL/token unset, `UNAVAILABLE` if unreachable (never crashes gateway or blocks live market data).
   - Proxy endpoints (all return standard Constitution envelope):
     * `GET /api/ml/health` -> proxies `GET /v1/health`
     * `GET /api/analysis/indicators/latest?timeframe=15min|1h|4h|1d` -> proxies `/v1/indicators/latest`
     * `GET /api/analysis/indicators/series?timeframe=&names=&start=&end=&limit=` -> proxies `/v1/indicators/series`
     * `GET /api/analysis/catalog` -> proxies `/v1/indicators/catalog`
     * `GET /api/analysis/snapshot?timeframe=15min|1h` -> proxies `/v1/analysis/snapshot`
     * `GET /api/analysis/patterns?timeframe=&start=&end=` -> proxies `/v1/analysis/patterns`
     * `GET /api/analysis/levels?timeframe=` -> proxies `/v1/analysis/levels`
     * `GET /api/analysis/structure?timeframe=&start=&end=` -> proxies `/v1/analysis/structure`
     * `GET /api/analysis/regime?timeframe=&start=&end=` -> proxies `/v1/analysis/regime/series`
     * `GET /api/analysis/mtf` -> proxies `/v1/analysis/mtf` (returns all 4 timeframes: `15min`, `1h`, `4h`, `1d`)
   - Extend `GET /api/market/health` additively with `ml_service: { configured, status, latency_ms }`.
   - WebSocket: after `candle_closed`, broadcast `{ type: "analysis_updated", ts, data: { as_of_candle } }` so clients refresh indicators/structure automatically.

3. MACRO & ECONOMIC NEWS CONTEXT (STEP 9 BACKEND)
   - Migration `migrations/gateway/002_context.sql`:
     * `economic_events(id bigserial pk, provider text not null, provider_event_id text null, country text not null, event text not null, category text not null, impact text not null check (impact in ('low','medium','high','unknown')), scheduled_at timestamptz not null, actual numeric null, forecast numeric null, previous numeric null, unit text null, fetched_at timestamptz not null default now(), updated_at timestamptz not null default now(), unique(provider, country, event, scheduled_at))`
     * `macro_observations(series_id text not null, observation_date date not null, value numeric null, available_at timestamptz not null, source text not null, fetched_at timestamptz not null default now(), primary key (series_id, observation_date))`
     * Enable ROW LEVEL SECURITY on both tables (no public policies).
   - `server/context/finnhub.ts`: fetches `https://finnhub.io/api/v1/calendar/economic?from=&to=` every 60 min (and every 5 min during ±30 min of high-impact US events); keeps US + G7 high-impact Gold drivers (FOMC/Fed, CPI, PCE, NFP, Unemployment, Claims, GDP, ISM, Retail Sales). Handles 401/403 gracefully as `UNAVAILABLE` ("Finnhub economic calendar not enabled on current plan").
   - `server/context/fred.ts`: daily fetch of `DFII10` (10Y TIPS Real Yield), `DGS10` (10Y Nominal Treasury Yield), `DTWEXBGS` (Nominal Broad USD Index — explicitly labelled Broad USD, not intraday DXY), and `T10YIE` (10Y Breakeven Inflation). Stores `available_at` using FRED `realtime_start` (or conservatively `observation_date + 1 day 00:00Z`).
   - Integrate both into `runTick()` at low priority so OANDA market data is never delayed.
   - Endpoints:
     * `GET /api/context/event-risk` -> `{ in_risk_window, window_minutes_before, window_minutes_after, next_high_impact: { event, country, scheduled_at, minutes_until, impact } | null, active_events }`
     * `GET /api/context/calendar?from=&to=&impact=`
     * `GET /api/context/macro` -> latest value, previous value, daily change, `available_at`, `source`, and 60-day history array per FRED series
     * `GET /api/context/status` -> `{ finnhub: { configured, status, last_fetch_at, error }, fred: { configured, status, last_fetch_at, error } }`

4. DASHBOARD INSTITUTIONAL TERMINAL LAYOUT (MATCHING TARGET DESIGN WITH RIGHT-HAND ANALYSIS SIDEBAR)
   Organize `DashboardPage` as a clean 2-column institutional terminal on desktop (left ~68–70% main chart + top compact quote/status strip; right ~30–32% sticky **Signal & Analysis Reasoning Sidebar**; stacks cleanly on mobile):
   - **Chart Header Bar (above `CandlestickChart`)**:
     * Left: `XAU/USD` + `Spot Gold` pill + live Mid price (large tabular) + NY daily change (`+$X.XX (+X.XX%)`) + Bid/Ask/Spread pill.
     * Right: Timeframe selector (`15m` | `1H` | `4H` | `1D`) and **`Rescan`** button (triggers immediate refresh of price, indicators, structure, and macro).
     * Sub-bar: Clean OHLC legend (`O`, `H`, `L`, `C`) + minimal right-aligned legend (`— EMA 9`, `— ML path` purple).
   - **Clean, Uncluttered `CandlestickChart` (`lightweight-charts`)**:
     * Keep the chart strictly minimal like an institutional execution screen: **candlesticks + subtle `EMA 9` line ONLY** (do NOT render Bollinger Bands, Supertrend, Session VWAP, S/R lines, Supply/Demand zones, or RSI/MACD sub-panes on the chart — all of those run in the Python backend to feed the ML models and the sidebar reasoning).
     * **ML Path Cone & TP/SL Chart Overlay API (ready for Step 14!)**:
       Add a typed prop/method `forecastOverlay?: { direction: 'BULLISH'|'BEARISH'|'NEUTRAL'; horizonMinutes: 15|60; entryPrice: number; targetPrice: number; intervalLow: number; intervalHigh: number; takeProfit?: number | null; stopLoss?: number | null } | null`.
       When non-null (Step 14+ trained predictions), draw:
       - Dashed green horizontal **Take Profit** line (`TP $...` label + green Y-axis price tag)
       - Dashed red horizontal **Stop Loss** line (`SL $...` label + red Y-axis price tag)
       - Blue solid current-price reference line + blue Y-axis tag
       - Dotted purple **`ML path`** curve extending right from the last candle to `+15m ML` / `+60m ML` with a translucent purple confidence fan (`intervalLow..intervalHigh`) and target endpoint dot!
       When `forecastOverlay` is `null` (now, before Step 14), draw NO fake cone or TP/SL lines.
   - **Right-Hand "Signal & Analysis Reasoning" Sidebar (`src/components/AnalysisSidebar.tsx`)**:
     Designed cleanly with dark `#151A23`/`#1B2230` cards, matching this exact top-to-bottom hierarchy:
     1. **Horizon Toggle (`15m` | `1H`) & ML Signal Bias**:
        - Label `ML signal bias` on left + coloured pill on right (`Bullish` green / `Bearish` red / `No Trade` neutral / `Model Not Trained` amber when Step 14 not yet trained).
     2. **Model Confidence Bar**:
        - `Model confidence` + percentage on right + smooth horizontal progress bar (`0–100%`; empty muted track with `"Awaiting Step 14 Trained Ensemble"` when not trained) + tiny subtitle *"Composite confidence score — not probability of profit"*.
     3. **3-Column Key Trade Levels**:
        - `Target level` | `Take profit` (`#00C087`) | `Stop loss` (`#F6465D`) — displays real values when active setup exists, or `—` when `NO_TRADE` / `NOT_TRAINED`.
     4. **Analysis Reasoning (Deterministic Computed Factor Breakdown)** with live `RSI <val>` badge on the right:
        - Renders horizontal green/red/neutral factor alignment bars derived **strictly from real computed Steps 6–9 endpoints** (zero fake numbers; each row shows `"Unavailable"` cleanly if its source is offline):
          * **10Y Real Yield & Broad USD** (from FRED `DFII10` & `DTWEXBGS` direction — gold inverse driver)
          * **4-Timeframe & Daily (`1D`) Alignment** (from `/api/analysis/mtf`: `15m`, `1H`, `4H`, `1D` score)
          * **EMA & Trend Structure** (from `/api/analysis/indicators/latest` + `/api/analysis/structure`: EMA 9/20/50 alignment, ADX, Supertrend)
          * **Momentum & VWAP Headroom** (from RSI 14, MACD histogram, Session VWAP position)
     5. **Bottom 2-Column Context Row**:
        - **Market Regime** pill/selector (real primary regime from `/api/analysis/snapshot`, e.g. `Trending Bullish`, `High Volatility`, `Sideways`, or `Unavailable`)
        - **Risk-Reward Ratio** (`1:X.X` when active trade setup exists, else `No Trade`)
     6. **Dual Candle Countdown (`15m` + `1H`) & Event-Risk Lockout Alert**:
        - Compact countdown + upcoming high-impact economic event countdown (amber warning banner when `in_risk_window === true`).

5. TECHNICAL ANALYSIS PAGE (FULL IMPLEMENTATION — STEPS 6, 8 & 9)
   Replace the Step 1 planned stub on `TechnicalAnalysisPage` with:
   - **4-Timeframe Institutional Matrix (`15m` | `1H` | `4H` | `1D Daily`)** with trend score bars, overall 5-state alignment badge, Daily bias, and countertrend alert.
   - **Indicator Tables** (`15m | 1H | 4H | 1D` tabs): Trend, Momentum, Volatility, and **Tick Volume** (badged `"OANDA Tick Volume"`, or disabled state when `volume_type === 'none'`), with deterministic plain-English rules in `/shared/indicatorRules.ts`.
   - **Market Structure & Levels**: Swings (`HH/HL/LH/LL`), BOS/CHoCH, Candlestick Patterns list (click jumps chart), Support/Resistance & PDH/PDL + Supply/Demand Zones table, Market Regime timeline strip.
   - **Macro Context & Economic Calendar**: FRED 10Y Real Yield (`DFII10`), 10Y Nominal (`DGS10`), Broad USD (`DTWEXBGS`) cards with 60-day Recharts sparklines, plus upcoming High-Impact Economic Events table (Finnhub).

6. DIAGNOSTICS, TESTS & DOCS
   - Extend `runDiagnosticsSelfTest` additively with `ml_service_reachable`, `finnhub_status`, `fred_status`, `event_risk_computes`.
   - Vitest unit tests: `ml_client` timeout/circuit-breaker/validation, Finnhub & FRED fixture parsers (incl. Finnhub 403 handling & `available_at`), event-risk ±30m window boundary logic, deterministic indicator rule texts, `AnalysisSidebar` honest `NOT_TRAINED` rendering (asserting zero fake prices/percentages).
   - Update `API.md`, `README.md`, `.env.example`, and `CHANGELOG.md` ("Steps 6, 8 & 9").
