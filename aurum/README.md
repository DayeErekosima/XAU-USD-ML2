# AURUM — XAU/USD Quantitative Analysis & Prediction Terminal

AURUM is an institutional quantitative analysis and prediction platform dedicated exclusively to **XAU/USD** (Gold vs. US Dollar) across dual **15min** (primary) and **1h** (confluence) horizons and 4-timeframe context (`15min`, `1h`, `4h`, `1d`).

## Current Milestone: Steps 6, 8 & 9 — ML Client, Technical & Structure UI, Macro/News Context & Institutional Terminal Layout

Steps 6, 8 & 9 extend Steps 1–4 additively with the gateway-to-`ml-service` analysis proxy, PostgreSQL migration `002_context.sql`, Finnhub economic calendar & FRED macro ingestion, the 2-column institutional Dashboard layout with sticky `AnalysisSidebar`, and the full `TechnicalAnalysisPage`.

### Architecture Overview

- **Gateway (`server/`)**: Node.js 20 + Express + strict TypeScript serving the React UI, REST `/api/*`, external scheduler hook `POST /internal/cron/tick`, and WebSocket `/ws` (`price`, `candle_closed`, `status`, `analysis_updated`, `heartbeat`).
- **ML Analysis Client (`server/ml_client/`)**: Typed Zod-validated HTTP proxy authenticating with `X-Service-Token`, 8s timeout, 5-failure/60s circuit breaker, and candle-timestamp-keyed cache covering all 10 `/api/ml/*` and `/api/analysis/*` endpoints.
- **Macro & Economic News Context (`server/context/`, `migrations/gateway/002_context.sql`)**:
  - **Finnhub (`finnhub.ts`)**: Ingests US & G7 high-impact Gold macro drivers (FOMC, CPI, PCE, NFP, Claims, GDP, ISM, Retail Sales) every 60m (5m during `±30m` risk windows) into `economic_events` (RLS enabled). Handles 401/403 gracefully as `UNAVAILABLE`.
  - **FRED (`fred.ts`)**: Daily ingestion of `DFII10` (10Y Real Yield), `DGS10` (10Y Nominal), `DTWEXBGS` (Trade-Weighted Broad US Dollar Index — explicitly labelled not intraday DXY), and `T10YIE` (10Y Breakeven Inflation) into `macro_observations` (RLS enabled) with conservative `available_at` anti-lookahead timestamps.
  - Low-priority background refresh inside `runTick()` so OANDA market data is never delayed.
- **Institutional Terminal UI (`src/`)**:
  - **2-Column Dashboard (`DashboardPage`, `CandlestickChart`, `AnalysisSidebar`)**: Uncluttered `lightweight-charts` v5 chart with live quote/spread header, `Rescan` button, subtle real `EMA 9` line, and typed Step 14 `forecastOverlay` renderer (strictly null-safe until Step 14 registers trained models), paired with a sticky right-hand `AnalysisSidebar` featuring Horizon toggle (`15m | 1H`), honest `Model Not Trained` ML bias/confidence/TP/SL slots, live RSI & 4 real computed reasoning factor bars, Market Regime & R:R, dual candle countdown, and Event-Risk lockout banner.
  - **Technical Analysis & Macro Page (`TechnicalAnalysisPage`)**: 4-Timeframe Institutional Matrix (`15m | 1H | 4H | 1D Daily`), deterministic indicator tables (`shared/indicatorRules.ts`) with OANDA Tick Volume badge/disabled state, swings (`HH/HL/LH/LL`), BOS/CHoCH, clickable candlestick patterns (jump to Dashboard chart), S/R + PDH/PDL + Supply/Demand zones, Market Regime strip, FRED 60-day Recharts sparklines, and Finnhub Economic Calendar.
  - **Settings**: Provider & Secret readiness (including ML Service, Finnhub, FRED), Market Data Operations, Data Integrity Soak Report, Data Quality Events, and 15-check Diagnostics Self-Test runner.

## Quick Start

1. Copy `.env.example` to `.env` and configure desired secrets (missing secrets never crash startup):
   ```bash
   cp .env.example .env
   ```
2. Install dependencies:
   ```bash
   npm install
   ```
3. Run development server (Express + Vite middleware + `/ws` on port 3000):
   ```bash
   npm run dev
   ```
4. Run automated tests, strict type check, and production build:
   ```bash
   npm test
   npm run lint
   npm run build
   ```
5. Production start (serves `dist/` + `/api/*` + `/ws`, defaulting to `PORT=8080`):
   ```bash
   npm run build && npm start
   ```

## Security & Data Honesty Principles

- **Zero Fabrication**: No simulated prices, candles, indicators, macro values, target prices, TP/SL levels, or confidence percentages are ever generated. Zero `Math.random()` in runtime paths.
- **Server-Only Secrets**: Provider tokens, `DATABASE_URL`, `ML_SERVICE_TOKEN`, `FINNHUB_API_KEY`, `FRED_API_KEY`, `GEMINI_API_KEY`, `ADMIN_TOKEN`, and `INTERNAL_CRON_SECRET` live strictly in server environment variables and are redacted from logs and error strings.
- **PostgreSQL RLS**: Every table (including `economic_events` and `macro_observations`) enables Row Level Security with zero public policies to block anonymous Supabase REST access.

*Quantitative analysis tool — not financial advice.*
