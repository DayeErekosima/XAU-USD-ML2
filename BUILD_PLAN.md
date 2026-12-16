# AURUM — XAU/USD Dual-Horizon (15m + 1H) AI Prediction Platform
## Multi-Step Build Plan for Google AI Studio, Cloud Run & Mac/Windows Desktop (v2)

> **How to use this document**
> 1. Complete **Step 0** (accounts, keys, database, GCS model bucket) manually.
> 2. For each step, copy the **PROMPT** block and send it to the tool named in **WHERE** (Google AI Studio *Build* or your local coding agent in this workspace for the Python ML service and Tauri desktop build).
> 3. Paste the **PROJECT CONSTITUTION** (Section 3) at the top of every prompt. It is the contract that keeps every step compatible with previous steps.
> 4. Run the **VALIDATION GATE**. Only move to the next step when every item passes. If something fails, use the **Fix Prompt Template** (Section 6).
> 5. **Checkpoint** after each passing step: export/commit to GitHub and tag it (`step-01`, `step-02`, …) so you can always roll back cleanly.

---

## 1. Architecture Decisions (Agreed v2)

| Decision | Choice | Why |
|---|---|---|
| Instrument | **XAU/USD (Gold) exclusively** | Real institutional liquidity, session structure, macro reactions, and order-book levels (unlike RNG-driven synthetic indices). |
| Prediction horizons | **Dual Horizon: `15min` + `1h`**, plus **`4h` & `1d` (Daily) trend context** | Independent ML ensembles predict both `15m` and `1H`. The `1H` prediction feeds directly into `15m` confidence/filtering, and you can switch to the `1H` signal whenever `15m` noise is high. |
| Build workflow | **Google AI Studio *Build*** (React UI + Node/TS Gateway) + **Local Workspace** (Python FastAPI ML service + Tauri Desktop packaging) | AI Studio builds and previews React/Node apps and deploys to Cloud Run, while Python handles leak-free indicator math, XGBoost, LightGBM, PyTorch LSTM/TCN, and backtesting. |
| Market data | **OANDA v20 API (Primary)** + **Twelve Data (Fallback)** | A free OANDA demo/live account provides **$0/month real-time Bid/Ask streaming**, **live spreads**, **tick volume** (unlocking OBV & VWAP), and 3–5 year backfills in ~2 minutes. Twelve Data serves as an automatic/configurable backup. |
| Database | **Managed PostgreSQL** (Supabase or Neon free tier) | Shared source of truth for Cloud Run services and your local/cloud daily training runner. |
| Economic & macro context | **Finnhub** (economic calendar) + **FRED** (10Y real/nominal yields, broad USD) | Powers the news panel and automatically suppresses signals ±30 min around high-impact releases (CPI, NFP, FOMC). |
| Serving & Retraining | **Cloud Run 24/7** + **Daily Challenger Retraining (Local Mac/PC or Cloud Run Job)** | Cloud Run collects candles and serves predictions 24/7. Every day during the 17:00–18:00 NY market break, the training script trains Challenger models, validates them against the live Champion, uploads winning weights to Google Cloud Storage (`gs://`), and hot-reloads `ml-service` with zero downtime. |
| Desktop & Mobile App | **Tauri v2 Native App (macOS `.dmg` & Windows `.exe`/`.msi`)** + **PWA** | Native lightweight MacBook & Windows terminal app (~10 MB) with OS candle-close notifications and menu-bar/system-tray live Gold price, connected to your 24/7 Cloud Run backend. |

> **Note on Task 1 structure:** The original Task 1 text mentions a Python market-data backend and Twelve Data. In this upgraded hybrid architecture, market data ingestion lives in the **Node/TypeScript Gateway** (so AI Studio can build and deploy it natively) behind a clean provider adapter (`OandaProvider` primary + `TwelveDataProvider` fallback), while keeping the exact required module names (`config`, `database`, `market_data`, `data_validation`, `api`, `websocket`), endpoints, and integrity rules. Python FastAPI powers the ML & quantitative analytics service where Python is strongest.

```mermaid
flowchart LR
  subgraph Clients["Native & Web Clients"]
    DESK["Tauri Desktop App (macOS .dmg / Windows .exe)"]
    WEB["Web / Installable PWA"]
  end
  subgraph AIStudio["AI Studio App → Cloud Run: gateway (24/7)"]
    UI["React + TS + Tailwind UI"]
    GW["Node/Express API + /ws"]
    ING["Ingestion: OANDA (primary) / Twelve Data (fallback), Finnhub, FRED"]
    LLM["AI Analyst (Gemini)"]
  end
  subgraph MLCloud["Local Codebase → Cloud Run: ml-service (24/7)"]
    ML["FastAPI: Indicators, Structure, 15m & 1H Ensembles, Backtests"]
  end
  subgraph Trainer["Daily 17:05 NY Retrainer (Mac/PC or Cloud Run Job)"]
    TR["Daily Challenger Training + Champion Gate"]
  end
  DB[("PostgreSQL (Supabase/Neon)")]
  GCS[("Cloud Storage: Model Artifacts")]
  SCH["Cloud Scheduler (1-min tick)"]
  OA["OANDA Stream & REST / Twelve Data"]

  DESK <--> GW
  WEB <--> GW
  UI <--> GW
  SCH --> GW
  ING <--> OA
  GW --> DB
  ING --> DB
  GW -- "X-Service-Token" --> ML
  ML -- "read-only market tables / own ml_* tables" --> DB
  ML <-- "hot-reload weights" --> GCS
  TR -- "read candles / write registry" --> DB
  TR -- "upload artifacts" --> GCS
  TR -- "POST /v1/models/reload" --> ML
  GW --> LLM
```

### Step Map (19 Steps)

| # | Where | Step | Builds on |
|---|---|---|---|
| 0 | Manual | Accounts (OANDA, Twelve Data, Supabase, Finnhub, FRED, GCP + GCS bucket), connectivity checks | – |
| 1 | AI Studio | App foundation, contracts, config, DB migrations (`15min` + `1d`), health, diagnostics | 0 |
| 2 | AI Studio | Market data engine: **OANDA primary + Twelve Data fallback**, validation, ingestion, backfill, gap detection, endpoints | 1 |
| 3 | AI Studio | Live dashboard: real Bid/Ask price card, OANDA live stream + `/ws`, `15m/1H/4H/1D` chart, dual countdowns, history | 2 |
| 4 | Local + AI Studio | Local 3–5 yr backfill, candle-close soak verification & Soak Report UI → **Task 1 complete locally** | 3 |
| 5 | Local (`ml-service`) | Python ML service foundation + indicator engine (`15m`, `1h`, `4h`, `1d`, incl. tick-volume OBV/VWAP) | 4 |
| 6 | AI Studio | Gateway ML client + Technical Analysis page + chart overlays (RSI/MACD/VWAP panes) | 5 |
| 7 | Local (`ml-service`) | Price action, swings, S/R & zones, **`15m/1H/4H/1D` multi-timeframe context**, regime detection | 6 |
| 8 | AI Studio | Market structure UI (patterns, levels, 4-timeframe alignment incl. Daily trend, regime) | 7 |
| 9 | AI Studio | Macro & news context (Finnhub calendar, FRED yields/USD, optional DXY), event-risk filter API | 8 |
| 10 | Local (`ml-service`) | Dataset, features, cost-aware labels & walk-forward baselines for **both `15min` and `1h` horizons** | 9 |
| 11 | Local (`ml-service`) | XGBoost + LightGBM (`15min` & `1h`), calibration, GCS model registry, hot-reload endpoint | 10 |
| 12 | Local (`ml-service`) | LSTM + TCN in PyTorch (`15min` & `1h`) | 11 |
| 13 | Local (`ml-service`) | Dual ensembles (`15m` + `1H`), **1H→15m confidence confluence**, Daily trend filter, trade setup library | 12 |
| 14 | Local + AI Studio | Live `15m` & `1H` prediction workflow, evaluator, horizon switcher UI, trade setups, AI Predictions page | 13 |
| 15 | Local + AI Studio | Backtesting engine (`15m`, `1H`, and `15m + 1H confluence` modes with real spreads) + Backtesting page | 14 |
| 16 | Local + AI Studio | **Daily continuous Challenger retraining** (local Mac/PC & Cloud Run Job), drift monitor, Model Performance page | 15 |
| 17 | AI Studio | AI Market Analyst (Gemini structured commentary across `15m`, `1H` & `1D`, number-verified) | 16 |
| 18 | Local + AI Studio | **Native MacBook (`.dmg`) & Windows (`.exe`) Desktop App (Tauri v2)** + PWA + OS signal notifications | 17 |
| 19 | Both + Cloud | Production hardening, security, **full Google Cloud Run + GCS + Cloud Scheduler go-live** & `v1.0.0` release | 18 |

---

## 2. Key Engineering Realities & Upgrades Built Into This Plan

1. **OANDA Primary + Twelve Data Fallback:**
   - OANDA's `/v3/instruments/XAU_USD/candles?price=MBA` gives **Mid, Bid, and Ask OHLC** plus **tick volume** (`volume_type='tick'`) and an explicit `complete` boolean. We store Mid OHLC as the canonical price, store `spread_close` (Ask − Bid at close) on each candle when available, and unlock volume indicators (OBV, session VWAP, volume spikes).
   - When running on Twelve Data fallback, `volume` is `null` (`volume_type='none'`), volume indicators auto-disable cleanly, and `ASSUMED_SPREAD_USD` is used and badged **ASSUMED**.
2. **Dual Prediction Horizons (`15min` + `1h`) & Cross-Horizon Confluence:**
   - Every ML table and model pipeline is keyed by `horizon IN ('15min', '1h')`.
   - At `:00`, the `1h` prediction runs first, followed immediately by the `15min` prediction. At `:15`, `:30`, and `:45`, the `15min` prediction uses the active `1h` forecast (from the most recent `:00` close) plus the `1d` (Daily) and `4h` trend scores.
   - **How `1H` improves `15m`:** When the `1H` ensemble predicts `BULLISH` with high probability and `1D` trend is supportive, aligned `15m` bullish signals receive a documented confidence bonus; when `15m` opposes an active high-confidence `1H` prediction, the signal filter either downgrades the tier or blocks the trade (`NO_TRADE`). And on the Dashboard, you can switch the primary view between **`15m` Mode**, **`1H` Mode**, or **Side-by-Side**.
3. **Daily (`1D`) Institutional Close Alignment:**
   - Forex/Gold daily candles close at **17:00 `America/New_York`** (21:00 or 22:00 UTC depending on US DST), *not* midnight UTC. Both `1d` candle ingestion/aggregation and daily change % follow the 17:00 NY rollover. We store `1d` completed candles alongside `15min` in `market_candles` so 5–10 years of Daily indicators (EMA 50/100/200) are available immediately without needing 10 years of 15m bars. `1h` and `4h` candles are aggregated deterministically from `15min` bars.
4. **Daily Continuous Retraining Without Overfitting:**
   - Retraining runs **daily at 17:05 `America/New_York`** (inside the daily 17:00–18:00 NY market break).
   - You can run the daily trainer on your **MacBook/Windows PC** (fast local CPU/Apple Silicon GPU) via a scheduled script *or* as a **Cloud Run Job** when away. Both write artifacts to `gs://<your-bucket>/models`, update Postgres, and call `POST /v1/models/reload` on `ml-service`.
   - **Champion/Challenger Gate:** A newly trained daily Challenger only replaces the live Champion if its out-of-sample validation log-loss / balanced accuracy meets or beats the current Champion (within tolerance) and beats baselines. If yesterday's market was pure freak noise that hurts generalization, the gate rejects promotion and keeps the proven Champion live.
5. **Cloud Run Modes (Scale-to-Zero vs. Always-On Streaming):**
   - Mode A (`OANDA_STREAM_ENABLED=false`, `--min-instances 0`, cheapest): Cloud Scheduler hits `POST /internal/cron/tick` every minute; near-zero cloud bill.
   - Mode B (`OANDA_STREAM_ENABLED=true`, `--min-instances 1` on `gateway`): Maintains a continuous free OANDA HTTP pricing stream for sub-second live Bid/Ask ticks (`data_status='LIVE'`).
6. **Strict No-Look-Ahead & Swing Lag:**
   - Every structural feature (swings, breakouts, zones, higher-timeframe bars) carries `available_at`. `15m` features at time `t` can only see the *most recently completed* `1h`, `4h`, and `1d` bars (`available_at <= t + 15m`)—never a currently forming `1h`, `4h`, or `1d` candle. Enforced by an automated truncation test across all features.
7. **Native Desktop App (`Tauri v2`):**
   - Compiles the React UI into a native ~10 MB `.dmg` (macOS Apple Silicon & Intel) and `.exe`/`.msi` (Windows) via GitHub Actions, with system-tray price display and native OS alerts when a `15m` or `1H` trade signal triggers.

---

## 3. PROJECT CONSTITUTION (Paste at the top of EVERY prompt)

```text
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
```

---

## 4. Shared Contracts Reference

### 4.1 Environment Variables

| Variable | Service | Step | Required | Notes |
|---|---|---|---|---|
| `MARKET_DATA_PROVIDER` | gateway | 2 | yes | `oanda` (default) \| `twelvedata` |
| `MARKET_DATA_FALLBACK_PROVIDER` | gateway | 2 | no | `twelvedata` \| `none` (default `twelvedata` if key present) |
| `OANDA_API_TOKEN` | gateway | 1 | yes (if oanda) | Server-side only; free Practice or Live token |
| `OANDA_ACCOUNT_ID` | gateway | 1 | yes (if oanda) | e.g. `101-001-...` |
| `OANDA_ENV` | gateway | 1 | yes (if oanda) | `practice` (`api-fxpractice.oanda.com`) \| `live` (`api-fxtrade.oanda.com`) |
| `OANDA_STREAM_ENABLED` | gateway | 3 | no | `false` (scale-to-zero) \| `true` (sub-second stream; use `--min-instances 1`) |
| `TWELVE_DATA_API_KEY` | gateway | 1 | fallback | Server-side only |
| `TWELVE_DATA_PLAN` | gateway | 2 | no | `free` \| `grow` \| `pro` (default `free`) |
| `DATABASE_URL` | both + trainer | 1 / 5 | yes | Pooled Postgres URL (`sslmode=require`) |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | gateway | 1 / 17 | step 17 | Server-side only |
| `ADMIN_TOKEN` | gateway | 1 | yes | Protects admin/diagnostics/backfill/config routes |
| `INTERNAL_CRON_SECRET` | gateway | 2 | prod | Protects `POST /internal/cron/tick` |
| `SCHEDULER_MODE` | gateway | 2 | yes | `internal` (local dev) \| `external` (Cloud Run) |
| `POLL_INTERVAL_SECONDS` | gateway | 2 | no | Default `15` for OANDA REST, `180` for Twelve Data free |
| `ASSUMED_SPREAD_USD` | both | 2 | no | Default `0.30`; only used when live bid/ask spread is absent |
| `ASSUMED_SLIPPAGE_USD` | ml | 10 | no | Default `0.10` |
| `BACKFILL_YEARS` | gateway | 2 | no | Default `3` (`15min`) and `10` (`1d`) |
| `FINNHUB_API_KEY` / `FRED_API_KEY` | gateway | 9 | no | Shows `UNAVAILABLE` cleanly if omitted |
| `ML_SERVICE_URL` / `ML_SERVICE_TOKEN` | gateway | 6 | step 6+ | Gateway → ML service auth |
| `SERVICE_TOKEN` | ml + trainer | 5 | yes | Must match `ML_SERVICE_TOKEN` |
| `MODEL_ARTIFACT_URI` | ml + trainer | 11 | step 11+ | `gs://<bucket>/models` (prod) or `./artifacts/models` (local dev) |
| `CORS_ALLOWED_ORIGINS` | gateway | 18 | step 18+ | Includes web URL + Tauri desktop origins (`tauri://localhost`, `http://tauri.localhost`) |
| `VITE_DEFAULT_API_BASE_URL` | frontend/desktop | 18 | desktop | Empty `""` on web; Cloud Run gateway URL in Tauri desktop build |

### 4.2 Table Ownership

| Owner | Tables (step created) |
|---|---|
| `gateway` | `market_candles` (1), `market_snapshot` (1), `ingestion_runs` (1), `data_quality_events` (1), `provider_usage` (1), `economic_events` (9), `macro_observations` (9), `app_settings` (14), `ai_commentary` (17) |
| `ml-service` | `ml_regime_models` (7), `ml_feature_sets` (10), `ml_experiments` (10), `ml_fold_results` (10), `ml_oos_predictions` (10), `ml_models` (11), `ml_ensembles` (13), `ml_predictions` (14), `ml_backtest_runs` (15), `ml_drift_reports` (16), `ml_retrain_runs` (16), `ml_decision_config_history` (16) |

---

## 5. STEP 0 — Pre-Flight Setup (Manual, ~45 min)

**Goal:** Verify every external account, database connection, and cloud bucket *before* writing code.

1. **OANDA (Primary Market Data — Free Practice or Live Account):**
   - Open an OANDA demo (`practice`) or `live` account, generate a Personal Access Token, and note your `ACCOUNT_ID`.
   - Test REST candles (Mid + Bid + Ask + Tick Volume) and live pricing (replace `TOKEN` and `ACCOUNT_ID`; use `api-fxtrade.oanda.com` if live):
     ```bash
     curl -H "Authorization: Bearer TOKEN" \
       "https://api-fxpractice.oanda.com/v3/instruments/XAU_USD/candles?granularity=M15&count=3&price=MBA"
     curl -H "Authorization: Bearer TOKEN" \
       "https://api-fxpractice.oanda.com/v3/accounts/ACCOUNT_ID/pricing?instruments=XAU_USD"
     ```
   - ✅ **Pass:** First command returns `candles[]` with `mid`, `bid`, `ask`, `volume` (integer tick volume), and `complete` boolean. Second returns real-time `bids` and `asks`.
2. **Twelve Data (Fallback Market Data):**
   - Sign up (free tier) and test:
     ```bash
     curl "https://api.twelvedata.com/time_series?symbol=XAU/USD&interval=15min&outputsize=3&timezone=UTC&apikey=YOUR_KEY"
     ```
3. **PostgreSQL (Supabase or Neon):**
   - Create project in the same region you'll use for Cloud Run (e.g. `us-east1` or `europe-west1`). Save both the **pooled** URL (port 6543 / `-pooler`) and **direct** URL (port 5432).
   - Test: `psql "YOUR_DATABASE_URL" -c "select version();"`
4. **Finnhub & FRED (Macro / News Context):**
   ```bash
   curl "https://finnhub.io/api/v1/calendar/economic?from=2026-12-01&to=2026-12-31&token=YOUR_FINNHUB_KEY"
   curl "https://api.stlouisfed.org/fred/series/observations?series_id=DFII10&api_key=YOUR_FRED_KEY&file_type=json&limit=3&sort_order=desc"
   ```
   *(If Finnhub returns 401/403 on free tier, note it; Step 9 handles it cleanly or supports FMP).*
5. **Google Cloud + Model Artifact Bucket:**
   - Enable Cloud Run, Cloud Scheduler, Secret Manager, Cloud Build, Artifact Registry, and Cloud Storage.
   - Authenticate locally (`gcloud auth login && gcloud auth application-default login`) and create the model bucket:
     ```bash
     gcloud storage buckets create gs://aurum-models-<your-project-id> --location=europe-west1 --uniform-bucket-level-access
     ```
6. **Secrets:** Run `openssl rand -hex 32` three times to generate `ADMIN_TOKEN`, `INTERNAL_CRON_SECRET`, and `ML_SERVICE_TOKEN`. Save all credentials in your password manager. **Never paste secrets into AI Studio prompts.**

**GATE 0:** OANDA (and/or Twelve Data) curl, `psql`, and `gcloud storage ls` all succeed.

---

## 6. Working Rules for Every Step

### 6.1 Fix Prompt Template (use whenever a gate item fails)
```text
[Paste PROJECT CONSTITUTION]
We are on STEP <N>. Validation gate item "<item>" FAILED.
Observed: <exact error / response body / log lines>
Expected: <pass criteria from the gate>
Fix ONLY what is needed to make this pass. Do not refactor unrelated code, do not change existing contracts,
and do not add mock data. Explain the root cause, list changed files, and add a regression test.
```

### 6.2 Session-Resume Prompt (new AI Studio chat or fresh session)
```text
[Paste PROJECT CONSTITUTION]
Context refresh: this project has completed steps 1..<N>. Read README.md, API.md and CHANGELOG.md in the codebase
to rebuild your understanding. Summarise the current architecture, endpoints, tables, env vars and WS message types
in under 45 lines. Do not change any code in this turn.
```

### 6.3 AI Studio & Hybrid Workflow Tips
- Send **one step per prompt**. If AI Studio stops mid-response, reply: *"Continue Step N from where you stopped; do not regenerate completed files."*
- Inspect every diff: reject any `Math.random`, sample candle arrays, hardcoded prices, or direct browser calls to OANDA / Twelve Data.
- Keep `VITE_DEFAULT_API_BASE_URL` empty (`""`) during normal web/AI Studio builds so relative `/api/*` paths work automatically; Step 18 uses it so the native Mac/Windows desktop app talks to your Cloud Run URL.

---

## 7. THE STEPS

---

### STEP 1 — Application Foundation, Contracts, Database & Diagnostics

**WHERE:** Google AI Studio (Build) — new full-stack app
**GOAL:** Deployable shell with dark institutional UI, config validation (OANDA + Twelve Data + DB + Gemini), Postgres migrations supporting `15min` and `1d` candles with optional real spreads, health endpoint, and self-test diagnostics. No live fetching yet.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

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
```

#### VALIDATION GATE 1
| # | Check | Pass criteria |
|---|---|---|
| 1.1 | App UI | All 6 pages navigate cleanly on desktop & mobile; zero fake prices/metrics |
| 1.2 | `GET /api/market/health` with DB configured | `ok:true`, `database.status:"OK"`, `001_market_core` applied |
| 1.3 | Supabase table check | All 5 tables exist with constraints and RLS enabled |
| 1.4 | Settings → Run self-test | All checks PASS; `select count(*) from market_candles` remains `0` |
| 1.5 | Bundle check & `npm test` | Zero secrets in frontend JS; all vitest tests pass |

**Checkpoint:** tag `step-01`.

---

### STEP 2 — Market Data Engine (OANDA Primary + Twelve Data Fallback) & Integrity Pipeline

**WHERE:** Google AI Studio (same app)
**GOAL:** Plug-and-play provider adapter with OANDA primary (real Bid/Ask spreads, tick volume, fast 3–5 yr `15min` + 10 yr `1d` backfill) and Twelve Data fallback, strict OHLC validation, NY trading calendar, local `1h`/`4h` aggregation, and all market REST endpoints.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 2 of 19 — MARKET DATA ENGINE (OANDA PRIMARY + TWELVE DATA FALLBACK)
Step 1 exists. Extend it; do not break existing routes or schema.

1. PROVIDER INTERFACE (server/market_data/provider.ts)
   Define MarketDataProvider { name: 'oanda'|'twelvedata', isConfigured(): boolean, fetchCandles(opts: {timeframe:'15min'|'1d', from?:Date, to?:Date, count?:number}): Promise<NormalizedCandle[]>, fetchLiveQuote(): Promise<LiveQuote> }.
   - OandaProvider (server/market_data/oanda.ts):
     Base URL: https://api-fxpractice.oanda.com (OANDA_ENV=practice) or https://api-fxtrade.oanda.com (live). Header: Authorization: Bearer <OANDA_API_TOKEN>.
     Instrument: XAU_USD -> normalised to symbol="XAU/USD".
     fetchCandles: GET /v3/instruments/XAU_USD/candles with granularity=M15 (for 15min) or D (for 1d, alignmentTimezone=America/New_York, dailyAlignment=17), price=MBA.
       Use `mid` for open/high/low/close; compute `spread_close = Number(ask.c) - Number(bid.c)`; `volume = Number(c.volume)`, `volume_type = 'tick'`;
       use OANDA's explicit `complete: boolean` flag so incomplete candles are NEVER stored in market_candles.
     fetchLiveQuote: GET /v3/accounts/<OANDA_ACCOUNT_ID>/pricing?instruments=XAU_USD -> bid = best bid, ask = best ask, price = (bid+ask)/2, spread = ask-bid, spread_is_assumed = false.
   - TwelveDataProvider (server/market_data/twelvedata.ts):
     Base URL: https://api.twelvedata.com (/time_series, /price). Check JSON body `status==="error"` even on HTTP 200!
     Credit budget manager (server/market_data/budget.ts) persisted in provider_usage (free plan: 8/min, 800/day; priority CANDLE_CLOSE > PRICE_POLL > BACKFILL).
     volume = null, volume_type = 'none', spread_close = null; live quote has bid/ask = null, spread = ASSUMED_SPREAD_USD, spread_is_assumed = true.
   - Failover manager: uses MARKET_DATA_PROVIDER; if its circuit breaker opens (5 consecutive failures -> open 5 min) and MARKET_DATA_FALLBACK_PROVIDER is configured,
     automatically fails over, logs a PROVIDER_FAILOVER event in data_quality_events, and surfaces active_provider in /api/market/status. Redact tokens in all errors/logs.

2. TRADING CALENDAR & SESSIONS (server/market_data/calendar.ts)
   - America/New_York IANA timezone (DST-safe): Gold open Sun 17:00 NY -> Fri 17:00 NY, daily break Mon-Thu 17:00-18:00 NY, configurable holidays JSON.
   - Functions: isMarketOpen(t), expectedSlots15m(from,to), currentTradingDayOpen(t) (most recent 17:00 NY), currentSessions(t) (Sydney, Tokyo, London, New York + overlaps), nextOpen(t), nextClose(t).

3. DATA VALIDATION (server/data_validation)
   - Pure unit-tested validateCandle(c, now): symbol === 'XAU/USD', timeframe in ('15min','1d'), aligned timestamp, completed (c.is_complete === true and end_time <= now),
     finite prices > 0, high >= max(open,close), low <= min(open,close), high >= low, spread_close >= 0 when non-null.
   - Reject invalid rows into data_quality_events (REJECTED_CANDLE); flag >3% single-bar jumps as SUSPECT_MOVE without rejecting. Never fabricate or interpolate.

4. INGESTION, AGGREGATION & BACKFILL (server/market_data/ingestion.ts)
   - insertCandles: INSERT ... ON CONFLICT (symbol, timeframe, timestamp) DO NOTHING. If existing row from same provider differs by >1e-4, log REVISION without overwriting.
   - runTick() protected by pg_advisory_lock:
     * When market closed: update snapshot data_status = MARKET_CLOSED.
     * Poll tick (every POLL_INTERVAL_SECONDS: default 15s for OANDA, 180s for Twelve Data): update market_snapshot (last_price, bid, ask, spread, spread_is_assumed, forming 15m candle OHLCV, previous_close).
     * Candle-close tick: right after :00/:15/:30/:45 (for 15min) and after 17:00 NY (for 1d), fetch & persist completed candles.
     * SCHEDULER_MODE=internal runs setInterval(10s); SCHEDULER_MODE=external runs via POST /internal/cron/tick (X-Cron-Secret).
   - Backfill (POST /api/admin/backfill): walks backward in 5000-bar pages to BACKFILL_YEARS (default 3 yrs for 15min, 10 yrs for 1d). With OANDA (~20-30 requests) throttle politely at 4 req/sec so 3+ years finishes in ~15-30 seconds; with Twelve Data respect credit budget. Resumable via ingestion_runs.cursor.
   - Gap detection & POST /api/admin/gap-repair: compares expectedSlots15m against stored candles; logs deduplicated MISSING_CANDLE events; attempts one provider repair per gap.
   - Higher-timeframe aggregation:
     * 1h and 4h candles are aggregated deterministically from stored 15min candles on UTC-aligned boundaries (returned as completed only after bucket close; include constituents count & partial flag).
     * 1d candles are served from stored timeframe='1d' rows (with fallback aggregation from 15min on 17:00 NY boundaries for recent days if 1d row hasn't landed yet).

5. ENDPOINTS (replace 501 stubs)
   - GET /api/market/price -> { price, bid, ask, spread, bid_ask_available, spread_is_assumed, forming_candle, previous_close, daily_change_abs, daily_change_pct, sessions, provider, provider_timestamp, fetched_at, age_seconds, volume, volume_type }
   - GET /api/market/candles?timeframe=15min|1h|4h|1d&limit=1..2000&before=&after=&include_forming=false
   - GET /api/market/history?timeframe=15min|1d&start=&end=&page_size=&cursor=
   - GET /api/market/status -> { server_time, market_open, sessions, next_open, next_close, active_provider, fallback_active, data_status, poll_interval_effective_s, last_success_at, circuit_state, credits, candles_15m:{count, earliest, latest}, candles_1d:{count, earliest, latest}, gaps:{last_24h, last_7d}, backfill }
   - GET /api/market/data-quality?limit=100&type=
   - Extend GET /api/market/health with provider health. Any symbol != XAU/USD -> 400 VALIDATION_ERROR.

6. UI (Settings -> Market Data panel) & DIAGNOSTICS
   - Show active provider (OANDA / Twelve Data), status, live spread vs assumed, 15m & 1d candle counts/ranges, Backfill Start/Resume button, Gap Repair button, Data Quality log.
   - Diagnostics self-test: active_provider_connectivity, fetch_latest_candles_valid, ingest_idempotency, calendar_dst_sanity, htf_aggregation_sanity.

7. TESTS & DOCS: vitest tests using recorded OANDA (`price=MBA`) and Twelve Data fixtures (incl. HTTP-200 error bodies), failover logic, calendar DST/weekend/daily-break, 1h/4h aggregation, validation rules. Update API.md, README.md, .env.example, CHANGELOG.md ("Step 2").
```

#### VALIDATION GATE 2
| # | Check | Pass criteria |
|---|---|---|
| 2.1 | Self-test | All checks PASS including `active_provider_connectivity` and `ingest_idempotency` |
| 2.2 | `GET /api/market/price` (OANDA active) | Real `bid`, `ask`, `spread` (`spread_is_assumed:false`), `volume_type:"tick"`, price matches live XAU/USD |
| 2.3 | Run Backfill (Settings) | With OANDA, 3 yrs of `15min` (~75k bars) + 10 yrs of `1d` (~2.6k bars) completes in < 2 min with 0 duplicates |
| 2.4 | SQL integrity checks | 0 duplicate timestamps; 0 rows with `high < max(open,close)` or `low > min(open,close)` |
| 2.5 | `GET /api/market/candles?timeframe=1h`, `4h`, `1d` | Clean OHLCV bars; 1h/4h match constituent 15m bars; no weekend false MISSING_CANDLE events |
| 2.6 | Fallback test | Temporarily set `MARKET_DATA_PROVIDER=twelvedata` (or invalid OANDA token with fallback enabled) → fails over cleanly and badges spread `ASSUMED` |

**Checkpoint:** tag `step-02`.

---

### STEP 3 — Live Dashboard, Free OANDA Tick Stream, Multi-Timeframe Chart & WebSocket

**WHERE:** Google AI Studio
**GOAL:** Complete Task 1 UI: real-time Bid/Ask GoldPriceCard, OANDA HTTP pricing stream (`LIVE` sub-second updates) + `/ws` broadcast with auto-reconnect, `15m / 1H / 4H / 1D` interactive candlestick chart, dual `15m` + `1H` candle countdowns, and historical data explorer.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 3 of 19 — LIVE DASHBOARD, STREAMING & INTERACTIVE CHART
Steps 1-2 exist. Extend; do not rewrite.

1. UPSTREAM OANDA STREAM + GATEWAY WEBSOCKET (server/websocket)
   - Gateway WebSocket server at `/ws` (`ws` package):
     * Reads market_snapshot + latest closed candle timestamps so multiple Cloud Run instances stay stateless-compatible; also receives in-process emitter events for instant sub-second push when streaming is active.
     * Broadcasts: `price` (price, bid, ask, spread, spread_is_assumed, forming_candle, daily_change_abs/pct, data_status, age_seconds),
       `candle_closed` ({ timeframe:'15min'|'1h'|'4h'|'1d', candle }), `status`, and 25s `heartbeat`. Supports client `{"type":"resync","since":"<UTC>"}`.
   - Optional upstream streaming:
     * `OANDA_STREAM_ENABLED=true` (free with OANDA!): connects to OANDA Pricing Stream `GET /v3/accounts/<ID>/pricing/stream?instruments=XAU_USD` (chunked JSON lines `PRICE` and `HEARTBEAT`),
       updates `market_snapshot` bid/ask/mid/spread and forming 15m candle high/low/close in real time (`data_status='LIVE'`), throttled to max 4 UI broadcasts/sec and periodic DB snapshot flush every 2s.
       On disconnect, reconnects with exponential backoff and seamlessly falls back to REST polling (`DELAYED`).
     * Keep `TWELVE_DATA_WS_ENABLED=false` flag for optional paid Twelve Data WS fallback.

2. FRONTEND STREAM HOOK (`useMarketStream`)
   - Connects to `/ws` (supports configurable gateway host for Step 18 desktop app), exponential backoff reconnect, automatic REST resync of missed candles on reconnect,
     automatic 10s REST polling fallback after 3 failed WS attempts, server-clock skew calibration.

3. DASHBOARD COMPONENTS
   - `GoldPriceCard`: live Mid price (tabular, subtle green/red flash), real Bid & Ask + live Spread in USD/pips (or `ASSUMED` badge on fallback),
     forming 15m candle OHLC + tick volume ("tick volume" badge when `volume_type='tick'`, "Not provided" when `none`), previous close, NY-session daily change ($ and %), active sessions, update timestamp & age.
   - `MarketStatus`: `LIVE` / `DELAYED` / `STALE` / `MARKET_CLOSED` / `UNAVAILABLE` / `NOT_CONFIGURED` status pill + banners, active provider badge (OANDA / Twelve Data), connection state.
   - `CandleCountdown`: dual countdown rings/timers showing time remaining in the current **15-Minute** candle AND current **1-Hour** candle (plus "Market closed — opens in …" on weekends/daily break).
   - `CandlestickChart`: TradingView Lightweight Charts (stable v4/v5 API).
     * Timeframe selector: **15m** (default) | **1H** | **4H** | **1D**, plus tick-volume histogram at bottom of main pane when `volume_type='tick'`.
     * Updates forming candle live; solidifies on `candle_closed`; lazy-loads history on left scroll; never fills weekend/break gaps; UTC/Local toggle.
     * Exposes clean internal overlay controller (lines, bands, zones, price lines, markers, synced sub-panes) for Steps 6, 8, and 14.
   - `HistoricalData`: paginated table (`15min` or `1d`), date filter, highlighted gap rows, data source & spread columns, CSV export.
   - Reserved honest slot at top-right of Dashboard: "Dual-Horizon AI Forecast (15m + 1H) — Planned (Step 14)" (zero placeholder numbers).

4. DIAGNOSTICS, TESTS & DOCS
   - Self-test adds `ws_loopback_handshake` and `snapshot_freshness`.
   - Vitest tests for WS reconnect/fallback/resync, OANDA stream line parser (`PRICE`/`HEARTBEAT`), dual 15m/1H countdown math, and null vs live Bid/Ask rendering.
   - Update API.md (`/ws` protocol), README.md, .env.example (`OANDA_STREAM_ENABLED=false`, `WS_PUSH_INTERVAL_MS=2000`), CHANGELOG.md ("Step 3").
```

#### VALIDATION GATE 3
| # | Check | Pass criteria |
|---|---|---|
| 3.1 | Live updates (`OANDA_STREAM_ENABLED=true` locally) | `data_status:"LIVE"`, sub-second Bid/Ask/Spread & forming candle updates on chart |
| 3.2 | Candle close at `:00/:15/:30/:45` | Closed candle locks in on chart and appears in `HistoricalData` automatically |
| 3.3 | Timeframe switch `15m / 1H / 4H / 1D` | All 4 views render real historical bars cleanly with visible weekend gaps |
| 3.4 | Offline / WS block test | Reconnects and backfills missed candles; switches to `POLLING_FALLBACK` if `/ws` blocked |
| 3.5 | Mobile (375px) & `npm test` | Clean responsive stack; all tests pass |

**Checkpoint:** tag `step-03`.

---

### STEP 4 — Local Full Backfill, Soak Report & Data Verification (Task 1 Complete Locally)

**WHERE:** Local (`./gateway`, running `SCHEDULER_MODE=internal` & `OANDA_STREAM_ENABLED=true`) + AI Studio for Soak Report panel
**GOAL:** Complete and verify Implementation Task 1 locally first (Cloud Run deployment is deferred to Step 19 when the entire system goes live): 3–5 years of `15min` + 10 years of `1d` Gold candles stored in Postgres, zero duplicates, and verified across multiple live candle closes & the NY daily break.

#### Procedure & Prompt
1. **Run Full Local Backfill:** Start `npm run dev` in `./gateway`, open `http://localhost:8080` → **Settings → Market Data** → enter `ADMIN_TOKEN` → click **Start Backfill**. With OANDA, 3–5 years of `15min` (~100k+ candles) and 10 years of `1d` candles finish in ~1–2 minutes.
2. **Add Soak Report Endpoint & Panel (AI Studio prompt):**
   ```text
   [Paste PROJECT CONSTITUTION]
   STEP 4 of 19 — DATA INTEGRITY SOAK REPORT (gateway)
   Add GET /api/admin/soak-report?hours=48 (X-Admin-Token) returning: calendar-expected vs stored 15m candle counts,
   duplicate count (must be 0), invalid OHLC count (must be 0), MISSING_CANDLE events grouped by date, REVISION and REJECTED counts,
   p95 candle-close ingestion latency (created_at - (timestamp + 15m)), spread coverage, and active provider uptime.
   Render a "Data Integrity & Soak Report" panel inside Settings -> Market Data. Add vitest tests + CHANGELOG ("Step 4").
   ```
3. **Verify Live Candle Closes Locally:** Leave the local server running across several 15m boundaries (and a 17:00–18:00 NY daily break if convenient) and confirm ≥99.5% open-market slot coverage, 0 duplicates, and 0 invalid OHLC rows.

**Checkpoint:** tag `v0.1-market-data-local`. ✅ **Task 1 Foundation Complete Locally.**

---

### STEP 5 — Python ML Service Foundation & Multi-Timeframe Indicator Engine (`15m/1H/4H/1D`)

**WHERE:** Local workspace (`./ml-service`, built here and deployed to Cloud Run)
**GOAL:** Single source of truth in Python for all technical & tick-volume indicators across `15min`, `1h`, `4h`, and `1d`, protected by an automated no-look-ahead test harness.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 5 of 19 — PYTHON ML SERVICE + TECHNICAL INDICATOR ENGINE
Gateway (Steps 1-4) stores completed XAU/USD '15min' and '1d' candles in market_candles (with tick volume & spread_close from OANDA).
Create ./ml-service in Python 3.11 + FastAPI. It reads gateway tables READ-ONLY and manages its own ml_* migrations.

1. STACK & STRUCTURE
   Python 3.11, FastAPI, uvicorn, pydantic v2, SQLAlchemy 2 + psycopg 3, pandas, numpy, pytest, ruff, mypy. Dockerfile + Makefile + deploy.sh.
   ml-service/app/: main.py, config.py (DATABASE_URL, SERVICE_TOKEN, MODEL_ARTIFACT_URI, ASSUMED_SPREAD_USD), security.py (X-Service-Token),
   db.py (read helpers + schema_migrations_ml runner), data/candles.py (loads 15min & 1d; aggregates 1h & 4h on UTC boundaries and 1d fallback on 17:00 NY boundaries, never returning incomplete higher-timeframe buckets),
   data/calendar.py (identical NY Gold calendar), indicators/ (trend.py, momentum.py, volatility.py, volume.py, registry.py), api/ (health.py, indicators.py).

2. INDICATORS (vectorised, exact documented Wilder/EMA formulas, supported on timeframe in 15min | 1h | 4h | 1d)
   - Trend: EMA 9/20/50/100/200, SMA 20/50/200, MACD(12,26,9), ADX(14) +DI/-DI, Supertrend(10,3).
   - Momentum: RSI(14), Stochastic RSI(14,14,3,3), Williams %R(14), ROC(10), Momentum(10).
   - Volatility: Bollinger Bands(20,2) + %B + Bandwidth, ATR(14), ATR%, Keltner Channels(20, 2×ATR10), Annualised Historical Volatility, Spread-to-ATR ratio (using spread_close when present else ASSUMED_SPREAD_USD).
   - Tick Volume (active whenever volume_type=='tick' from OANDA; returns UNAVAILABLE_NO_VOLUME cleanly if null):
     Volume SMA(20), Relative Volume (RVOL = vol / SMA20), Volume Spike (>2.0 RVOL), On-Balance Volume (OBV) + OBV EMA(20), Volume-Price Divergence, Session VWAP (resets at 18:00 NY daily open) + distance to VWAP in ATR.

3. ENDPOINTS (X-Service-Token except /v1/health)
   - GET /v1/health -> DB latency, candle counts (15min & 1d), latest timestamps.
   - GET /v1/indicators/latest?timeframe=15min|1h|4h|1d -> values at latest completed bar + volume_type note ("tick" vs "none").
   - GET /v1/indicators/series?timeframe=15min|1h|4h|1d&names=...&start=&end=&limit=<=2000 -> loads sufficient warm-up bars prior to `start` so values match full-history calculation to 1e-9.
   - GET /v1/indicators/catalog

4. NO-LOOK-AHEAD HARNESS (`tests/test_no_lookahead.py`): truncation test `fn(df[:n]) == fn(df)[:n]` across 25 random cut points for EVERY indicator (including Session VWAP resets and 1h/4h/1d loaders). Golden reference tests + auth tests.
```

#### VALIDATION GATE 5
| # | Check | Pass criteria |
|---|---|---|
| 5.1 | `make test` | All indicator golden tests and truncation no-look-ahead tests pass |
| 5.2 | `/v1/indicators/latest?timeframe=15min` & `1d` | Valid values; OANDA tick volume unlocks OBV, RVOL & Session VWAP (`volume_type:"tick"`) |
| 5.3 | Deploy `aurum-ml` to Cloud Run | `/v1/health` returns OK; unauthenticated `/v1/indicators/latest` returns 401 |

**Checkpoint:** tag `ml-step-05`.

---

### STEP 6 — Gateway ML Client, Technical Analysis Page & Chart Overlays

**WHERE:** Google AI Studio
**GOAL:** Connect Gateway to `ml-service`, render Trend/Momentum/Volatility/Tick-Volume panels across `15m / 1H / 4H / 1D`, and add EMA, Bollinger, Keltner, Supertrend, Session VWAP, RSI & MACD panes to the chart.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 6 of 19 — ML CLIENT + TECHNICAL ANALYSIS UI (PART 1)
ml-service (Step 5) is deployed with /v1/health, /v1/indicators/latest?timeframe=15min|1h|4h|1d, /v1/indicators/series, /v1/indicators/catalog.

1. `server/ml_client`: typed zod-validated client using `ML_SERVICE_URL` and `ML_SERVICE_TOKEN`, 8s timeout, circuit breaker, cache keyed by `(timeframe, latest_candle_ts)`.
2. Gateway proxies: `GET /api/analysis/indicators/latest?timeframe=15min|1h|4h|1d`, `/api/analysis/indicators/series`, `/api/analysis/catalog`, `/api/ml/health`. Broadcast WS `analysis_updated` after closed candles.
3. Technical Analysis page: timeframe tabs (`15m` | `1H` | `4H` | `1D`), grouped cards (Trend, Momentum, Volatility, Tick Volume — explicitly badged "OANDA Tick Volume" when `tick`, or disabled message if `none`), deterministic plain-English state badges (`/shared/indicatorRules.ts`).
4. `CandlestickChart` overlays (persisted in localStorage): EMA 9/20/50/200, SMA 50/200, Bollinger Bands, Keltner Channels, Supertrend, **Session VWAP**, plus synced sub-panes for **RSI(14)** and **MACD(12,26,9)**.
5. Dashboard compact `TechnicalSnapshot` card + Diagnostics `ml_service_reachable`. Vitest tests + docs + CHANGELOG ("Step 6").
```

#### VALIDATION GATE 6
| # | Check | Pass criteria |
|---|---|---|
| 6.1 | TA Page (`15m`, `1H`, `4H`, `1D` tabs) | All 4 timeframes load real indicators; Tick Volume explicitly labelled as OTC tick volume |
| 6.2 | Chart overlays & sub-panes | Session VWAP, EMAs, BB, Supertrend, RSI, and MACD stay time-synced when zooming/scrolling |
| 6.3 | Resilience | Stopping `ml-service` shows `UNAVAILABLE` on TA cards while live market price/chart keep working |

**Checkpoint:** tag `step-06`.

---

### STEP 7 — Price Action, Support/Resistance, 4-Timeframe Context (`15m/1H/4H/1D`) & Market Regime

**WHERE:** Local workspace (`./ml-service`)
**GOAL:** Candlestick patterns, confirmed swings, S/R & supply/demand zones, **4-layer Multi-Timeframe Alignment (`15m` + `1H` + `4H` + `1D` Daily trend)**, and statistical/rule-based regime detection—all tagged with `available_at` to prevent look-ahead.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 7 of 19 — MARKET STRUCTURE, 4-TF ALIGNMENT (INCL. DAILY) & REGIME ENGINE (ml-service)
Extend Step 5. Every output MUST carry `as_of_candle` and `available_at` (e.g. a 3-bar right-confirmed swing high at bar t has available_at = close of bar t+3; a 1h/4h/1d bar has available_at = its close timestamp).

1. `app/patterns/candles.py` (supported on `15min` and `1h`): bullish/bearish engulfing, hammer, shooting star, doji, morning star, evening star, pin bar, inside bar (ATR-normalised strength 0..1).
2. `app/structure/swings.py` & `levels.py` & `breakouts.py` (on `15min` and `1h`, plus major `1d` swing levels):
   - Confirmed fractal swings (HH/HL/LH/LL), UPTREND/DOWNTREND/RANGE state, BOS/CHoCH.
   - S/R clusters (combining 15m, 1h, and major 1d levels + previous day high/low PDH/PDL!), dynamic S/R (EMA50/200, Session VWAP), supply/demand zones (fresh/tested/broken), psychological round numbers ($5/$10/$25/$50/$100), breakouts & false breakouts.
3. `app/context/mtf.py` — **4-Timeframe Institutional Context (`15min`, `1h`, `4h`, `1d` Daily)**:
   - Computes trend score in `[-1, +1]` for each of `15min`, `1h`, `4h`, and `1d` using *only completed buckets as of evaluation time t* (never look inside a forming 1h, 4h, or 1d candle!).
   - Outputs per-timeframe trend score/direction, overall alignment (`STRONG_BULLISH`, `WEAK_BULLISH`, `MIXED`, `WEAK_BEARISH`, `STRONG_BEARISH`), `daily_trend` (`BULLISH`|`BEARISH`|`NEUTRAL`), `hourly_trend`, and `countertrend_15m` / `countertrend_1h` flags.
4. `app/regime/`:
   - Rule-based classifier (`TRENDING_BULLISH`, `TRENDING_BEARISH`, `SIDEWAYS`, `HIGH_VOLATILITY`, `LOW_VOLATILITY`, `BREAKOUT`, `POTENTIAL_REVERSAL`) + forward-filtered Gaussian HMM (`ml_regime_models`, migration 002) + EWMA volatility clustering. Supported for both `15min` and `1h` frames.
5. Endpoints: `GET /v1/analysis/snapshot?timeframe=15min|1h`, `/v1/analysis/patterns`, `/v1/analysis/levels` (incl. PDH/PDL & Daily levels), `/v1/analysis/mtf` (returns all 4 timeframes: 15m, 1h, 4h, 1d), `/v1/analysis/regime/series`.
6. Register ALL new functions in `test_no_lookahead.py` (explicitly verifying that evaluating MTF at 14:30 UTC uses the 13:00-14:00 1h bar, the 12:00-16:00 previous 4h bar at 08:00-12:00, and yesterday's completed 17:00 NY 1d bar). Docs + CHANGELOG ("Step 7").
```

#### VALIDATION GATE 7
| # | Check | Pass criteria |
|---|---|---|
| 7.1 | `make test` | 100% pass on pattern, swing confirmation lag, and 4-TF no-look-ahead truncation tests |
| 7.2 | `/v1/analysis/mtf` | Shows all 4 timeframes (`15min`, `1h`, `4h`, `1d`) using strictly completed higher-TF bars |
| 7.3 | `/v1/analysis/levels` | Includes clustered S/R, Previous Day High/Low (PDH/PDL), supply/demand zones, and round levels |

**Checkpoint:** tag `ml-step-07`.

---

### STEP 8 — Market Structure UI (Patterns, PDH/PDL & Zones, 4-TF Daily Alignment, Regime)

**WHERE:** Google AI Studio
**GOAL:** Display 4-timeframe alignment (`15m / 1H / 4H / 1D`), market structure, patterns, S/R + PDH/PDL zones, and market regimes across the TA page and interactive chart.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 8 of 19 — MARKET STRUCTURE & 4-TIMEFRAME UI
Proxy Step 7 endpoints (`/api/analysis/snapshot?timeframe=15min|1h`, `/patterns`, `/levels`, `/structure`, `/regime`, `/mtf`).

1. Technical Analysis Page additions:
   - **Multi-Timeframe Matrix (4 Tiles: `15m` | `1H` | `4H` | `1D Daily`)**: trend score bars, overall 5-state alignment badge, Daily bias badge, and countertrend alerts.
   - Market Structure (HH/HL/LH/LL, BOS/CHoCH), Candlestick Patterns list (click to focus candle on chart), Support/Resistance & Supply/Demand table (highlighting Major 1D & Previous Day High/Low levels), and Market Regime card + timeline strip.
2. Chart overlays (toggleable): S/R lines, PDH/PDL lines, shaded Supply/Demand zones, psychological levels, and candlestick pattern / breakout markers.
3. Dashboard `MarketContextCard` showing Regime + `15m / 1H / 4H / 1D` alignment pills + nearest S/R. Tests + docs + CHANGELOG ("Step 8").
```

#### VALIDATION GATE 8
| # | Check | Pass criteria |
|---|---|---|
| 8.1 | 4-Timeframe Matrix | `15m`, `1H`, `4H`, and `1D` tiles render accurately on TA page and Dashboard summary |
| 8.2 | Chart structure overlays | S/R, PDH/PDL, shaded zones, and pattern markers toggle cleanly on both `15m` and `1H` charts |

**Checkpoint:** tag `step-08`.

---

### STEP 9 — Gold Macro & News Context (Finnhub Calendar, FRED Yields/USD) & Event-Risk Lockout

**WHERE:** Google AI Studio
**GOAL:** Ingest high-impact US/Gold economic releases (CPI, NFP, FOMC, GDP, PCE) and FRED real yields (`DFII10`, `DGS10`, `DTWEXBGS`), and expose the event-risk lockout window so signals auto-pause around news spikes.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 9 of 19 — GOLD MACRO & HIGH-IMPACT NEWS CONTEXT (gateway)

1. Gateway migration `002_context.sql`: `economic_events` and `macro_observations` (with `available_at` vintage timestamp so ML features never leak future macro prints; RLS enabled; SELECT granted to `ml_service`).
2. Finnhub economic calendar (`FINNHUB_API_KEY`, graceful `UNAVAILABLE` on 401/403 or missing key, plus optional FMP fallback if configured) + FRED daily series (`DFII10` 10Y Real Yield, `DGS10` 10Y Nominal, `DTWEXBGS` Broad USD, `T10YIE` Breakeven).
3. Endpoints: `GET /api/context/event-risk` (`in_risk_window` true within configurable `-30m..+30m` of high-impact US events, `next_high_impact`, `active_events`), `/api/context/calendar`, `/api/context/macro`, `/api/context/status`.
4. UI: Dashboard `MarketNewsCard` with live countdown to next high-impact release and amber Event-Risk Lockout banner when active; TA page `MacroContextPanel` with 60-day yield/USD sparklines. Tests + docs + CHANGELOG ("Step 9").
```

#### VALIDATION GATE 9
| # | Check | Pass criteria |
|---|---|---|
| 9.1 | Calendar & Macro accuracy | Upcoming high-impact US events and FRED `DFII10`/`DGS10` values match public sources |
| 9.2 | Event-risk window | `in_risk_window` triggers accurately ±30 min around high-impact events |

**Checkpoint:** tag `step-09`.

---

### STEP 10 — Dual-Horizon (`15min` & `1h`) Feature Pipeline, Cost-Aware Labels, Walk-Forward & Baselines

**WHERE:** Local workspace (`./ml-service`)
**GOAL:** Leak-proof feature engineering, cost-adjusted labels, walk-forward framework, and baseline benchmarks parameterized for **both `15min` and `1h` prediction horizons**.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 10 of 19 — DUAL-HORIZON RESEARCH PIPELINE (ml-service). No ML models yet.

Parameterize the entire research pipeline by `horizon: Literal["15min", "1h"]`.

1. FEATURES (`app/features/`):
   `build_feature_matrix(horizon, start, end)` builds rows indexed by completed candle open time `t` of that horizon, using ONLY data with `available_at <= close_time(t)`:
   - Price & Candle Anatomy: log returns lag 1..12, rolling return sums, body/range, upper/lower wick ratios, close-location value.
   - Trend, Momentum & Volatility (on `horizon` bars): ATR-normalised distance to EMA 9/20/50/100/200 & Session VWAP, EMA slopes, MACD/ATR, ADX/+DI/-DI, Supertrend, RSI, StochRSI, Williams %R, ROC, BB %B & width, Keltner position, rolling vol, live spread-to-ATR ratio (`spread_close` when present else `ASSUMED_SPREAD_USD`).
   - Tick Volume features (when `volume_type=='tick'`): RVOL, OBV slope, volume spike flag, VWAP deviation.
   - Market Structure & Regime (from Step 7 via `available_at`): structure state, distance to nearest S/R & PDH/PDL in ATR, supply/demand zone flags, pattern strengths, HMM filtered regime probabilities.
   - **4-Timeframe Institutional Context (`15m`, `1h`, `4h`, `1d` Daily)**: completed trend scores for all 4 timeframes, **Daily (`1d`) trend score & distance to Daily EMA50/200**, alignment state, countertrend flags.
   - Session, Calendar & Macro/Event Context: cyclical hour/day-of-week, London/NY overlap flags, minutes to 17:00 NY daily break, `in_risk_window`, as-of `DFII10`/`DGS10`/`DTWEXBGS` changes.
   - Compute deterministic `feature_schema_hash` per horizon.

2. COST-AWARE LABELS (`app/labels/`):
   For bar `t` of `horizon` (`15min` or `1h`), target is `close_{t+1}` where `t+1` is the immediately next open-market slot (drop samples across weekend/daily breaks or gaps).
   `r_usd = close_{t+1} - close_t`. Class = `UP` if `r_usd > theta_t`, `DOWN` if `r_usd < -theta_t`, else `NEUTRAL`, where
   `theta_t = max(spread_t + 2 * ASSUMED_SLIPPAGE_USD, k * ATR14_t)` (`k` tuned on train fold ONLY to keep NEUTRAL ~30-35%).

3. WALK-FORWARD & METRICS (`app/validation/` & `app/evaluation/`):
   Chronological rolling/expanding folds (`train=12m, val=1m, test=1m, step=1m`, embargo = 4 bars for `15min`, 2 bars for `1h`). Zero shuffling.
   Metrics: directional accuracy + coverage, balanced accuracy, macro F1, ROC-AUC, multiclass Brier score, ECE calibration error, MAE/RMSE, and block-bootstrap 95% CIs.

4. BASELINES & LEAKAGE TESTS:
   Baselines: previous-candle, momentum, SMA crossover, Session-VWAP trend, majority class.
   Tests: truncation no-look-ahead for every feature on both `15min` and `1h` (verifying `15min` never sees inside a forming `1h` or `1d` bar!), permuted-label ≈50% test, future-canary detection test.
   Migration `003_research.sql`: `ml_feature_sets`, `ml_experiments`, `ml_fold_results`, `ml_oos_predictions` (all include `horizon text not null check (horizon in ('15min','1h'))`).
   CLI `python -m app.research.run_baselines --horizon 15min` and `--horizon 1h` -> compare `15min` vs `1h` signal-to-noise directly in `reports/baselines_<date>.md`.
```

#### VALIDATION GATE 10
| # | Check | Pass criteria |
|---|---|---|
| 10.1 | `make test` | All truncation no-look-ahead, canary, and permuted-label tests pass for both `15min` and `1h` |
| 10.2 | Baseline report (`15min` vs `1h`) | Full walk-forward baseline report generated for both horizons with 95% confidence intervals |

**Checkpoint:** tag `ml-step-10`.

---

### STEP 11 — XGBoost & LightGBM (`15min` & `1h`), GCS Model Registry & Hot-Reload

**WHERE:** Local workspace (`./ml-service`)
**GOAL:** Train calibrated XGBoost & LightGBM models for **both `15min` and `1h`**, store versioned artifacts in Google Cloud Storage (`MODEL_ARTIFACT_URI`), and support zero-downtime hot-reloading (`POST /v1/models/reload`) for daily retraining.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 11 of 19 — XGBOOST & LIGHTGBM + GCS REGISTRY + HOT-RELOAD (ml-service)

1. `BaseModel` interface supporting `horizon in ('15min','1h')`: `XGBoostModel` and `LightGBMModel` (3-class probability + move regressor + q10/q50/q90 quantiles, Optuna tuning on train/val only, probability calibration on val only).
2. Walk-forward evaluation across all folds for **both `15min` and `1h`**; save OOS predictions to `ml_oos_predictions`; compare against Step 10 baselines with paired bootstrap CIs (`reports/gbm_15m_vs_1h_<date>.md`).
3. Migration `004_models.sql`: `ml_models` table (includes `horizon`, `model_key`, `version`, `status`, `feature_schema_hash`, `oos_metrics`, `artifact_uri`, `artifact_sha256`, `is_champion`).
   Artifact storage module supports both local paths (`./artifacts/models`) and GCS (`gs://...` via `google-cloud-storage`), verifying SHA-256 on load.
4. **Zero-Downtime Hot-Reload**: in-memory thread-safe model cache keyed by `(horizon, model_key)` + `POST /v1/models/reload` (X-Service-Token) which queries `ml_models` for current `is_champion=true` models, downloads any new version from GCS, verifies SHA-256 & `feature_schema_hash`, and atomically swaps the active in-memory models.
5. Endpoints & CLI: `GET /v1/models?horizon=`, `POST /v1/models/{horizon}/{model_key}/infer-latest`, `POST /v1/models/reload`.
   CLI: `python -m app.train --horizon 15min|1h --model xgb|lgbm --walk-forward --register` and `python -m app.models.promote`. Tests + docs + CHANGELOG ("Step 11").
```

#### VALIDATION GATE 11
| # | Check | Pass criteria |
|---|---|---|
| 11.1 | Walk-forward `15min` & `1h` reports | Complete OOS comparison of XGBoost & LightGBM on both `15min` and `1h` vs baselines |
| 11.2 | GCS upload & hot-reload | Train locally → artifact uploads to `gs://...` → `POST /v1/models/reload` on Cloud Run loads the new model version in <2s without restarting |

**Checkpoint:** tag `ml-step-11`.

---

### STEP 12 — Deep Learning: PyTorch LSTM & TCN (`15min` & `1h`, Apple Silicon / CUDA / CPU)

**WHERE:** Local workspace (`./ml-service`)
**GOAL:** Train causal sequential LSTM and TCN models for both `15min` and `1h` horizons, automatically accelerating training on MacBook Apple Silicon (`mps`) or Windows NVIDIA GPU (`cuda`), while exporting portable CPU-ready weights for Cloud Run inference.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 12 of 19 — PYTORCH LSTM & TCN FOR 15MIN & 1H (ml-service)
Reuse Step 11 BaseModel, walk-forward, calibration, GCS registry, and hot-reload.

1. Auto-device selection for training: detect `cuda` (Windows/Linux GPU) -> `mps` (MacBook Apple Silicon GPU) -> `cpu`, while always saving device-agnostic CPU-loadable artifacts (`map_location="cpu"`) so Cloud Run CPU inference works seamlessly (<300ms latency).
2. Sequence builder (`L=64` bars for `15min`, `L=48` bars for `1h`), gap-aware, train-only `RobustScaler` bundled inside the artifact.
3. `LSTMModel` (2-layer LSTM + 3-class, move, and pinball-quantile heads) and `TCNModel` (dilated causal 1D residual conv blocks, unit-tested for strict causality).
4. Train & evaluate across walk-forward folds for both `15min` and `1h`, calibrate on validation, upload to GCS, register in `ml_models`, and verify `POST /v1/models/reload`.
5. Tests (TCN causality, sequence no-look-ahead, MPS/CPU cross-load determinism) + `reports/dl_15m_vs_1h_<date>.md` + CHANGELOG ("Step 12").
```

#### VALIDATION GATE 12
| # | Check | Pass criteria |
|---|---|---|
| 12.1 | Causality & cross-device load | TCN causality passes; model trained on Mac (`mps` or `cpu`) loads & infers identically on Cloud Run Linux CPU |
| 12.2 | 4-Model benchmark | Full `15min` and `1h` OOS comparison across XGB, LGBM, LSTM, TCN, and baselines |

**Checkpoint:** tag `ml-step-12`.

---

### STEP 13 — Dual Ensembles (`15m` & `1H`), Cross-Horizon Confluence (`1H` + `1D` → `15m`) & Trade Setups

**WHERE:** Local workspace (`./ml-service`)
**GOAL:** Build ensembles for **both `15min` and `1h`**, wire the **`1h` ensemble forecast + `1d` Daily trend directly into the `15min` confidence & trade filter**, and generate risk-managed trade setups.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 13 of 19 — DUAL ENSEMBLES + 1H/1D CONFLUENCE ENGINE + TRADE SETUPS (ml-service)

1. DUAL ENSEMBLES (`app/ensemble/`, migration `005_ensembles.sql` `ml_ensembles` with `horizon in ('15min','1h')`):
   - Out-of-fold validation weighting (`exp(-LogLoss/tau)` or regularized stacking) fitted per horizon (`15min` ensemble and `1h` ensemble).
   - Split-conformal 80% prediction intervals (`interval_low`, `interval_high`) and Jensen-Shannon model disagreement score `[0, 1]` per horizon.
   - Integrated into `POST /v1/models/reload`.

2. CROSS-HORIZON CONFLUENCE & CONFIDENCE (`app/decision/confluence.py`):
   - When scoring a `15min` prediction at time `t`, also read the active `1h` ensemble prediction (from the most recent completed `:00` 1h bar, or run `1h` first when `t` is on an hour boundary) AND the completed `1d` (Daily) trend score from Step 7:
     * **Alignment Bonus**: if `15min` direction == `1h` predicted direction (with `1h` p_dir > neutral) AND aligns with `1d` Daily trend, boost `confidence_score` (documented bounded bonus, e.g. up to +10..15 pts) and record `confluence_state = "FULL_15M_1H_1D_ALIGNMENT"`.
     * **1H Support**: if `15min` aligns with `1h` forecast while `1d` is neutral -> `"1H_ALIGNED"`.
     * **1H Conflict Penalty / Gate**: if `15min` direction actively opposes a moderate/high-confidence `1h` prediction (`1h` confidence >= configurable threshold, default 60), apply confidence penalty and fail the `hourly_confluence_gate` -> `NO_TRADE` (configurable: `BLOCK` | `DOWNGRADE_TIER` | `OFF`, so backtests in Step 15 can prove the exact accuracy lift from `1H` + `1D` filtering!).
   - When scoring a `1h` prediction directly, incorporate `4h` and `1d` (Daily) trend alignment into `1h` confidence and gates.

3. SIGNAL FILTER (`decide(horizon, inputs, config)`) & TRADE SETUP (`trade_setup(horizon, ...)`):
   - Gates: ensemble `TRAINED`, data fresh, market open & not pre-close, `confidence_score >= min_threshold`, `disagreement <= max`, `|expected_move| >= cost_multiple * (live_spread_or_assumed + 2*slippage)`, regime policy, `hourly_confluence_gate` & `daily_trend_gate`, and `event_risk` lockout.
   - Trade Setup (only when `BUY` or `SELL`): `MARKET` or pullback `PENDING` entry, structural + ATR-bounded Stop-Loss (`15min` scaled to 15m ATR/swings; `1h` scaled to 1h ATR/swings), `TP1/TP2/TP3` (`1.0R/1.5R/2.0R` capped at major opposing S/R or PDH/PDL), horizon time-stop (`15m` or `60m`), and structured invalidation rules.

4. API: `POST /v1/predictions/preview?horizon=15min|1h`, `GET /v1/ensemble?horizon=`, `GET /v1/decision/config`, `GET /v1/models/reliability?horizon=`.
5. Walk-forward validation proof: evaluate `15min` raw vs `15min + 1h/1d confluence` vs `1h` standalone on OOS folds and write `reports/ensemble_confluence_<date>.md`. Tests + docs + CHANGELOG ("Step 13").
```

#### VALIDATION GATE 13
| # | Check | Pass criteria |
|---|---|---|
| 13.1 | OOS Confluence Report | Measures and documents exact accuracy & precision lift of `15m + 1H/1D confluence` vs raw `15m` and standalone `1H` |
| 13.2 | Gate transparency | `POST /v1/predictions/preview?horizon=15min` & `1h` return complete confluence breakdown, gates, and deterministic trade setups |

**Checkpoint:** tag `ml-step-13`.

---

### STEP 14 — Live Dual-Horizon (`15m` + `1H`) Prediction Workflow, Evaluator & Horizon Switcher UI

**WHERE:** Part A Local (`./ml-service`), Part B Google AI Studio (Gateway + UI)
**GOAL:** Automated live predictions for **both `15m` and `1H`**, automatic outcome scoring as candles mature, and a Dashboard Horizon Switcher (`15m` | `1H` | `Dual View`) so you always have the `1H` forecast and `1D` trend right beside `15m`.

#### PROMPT A (Local — `ml-service`)
```text
[Paste PROJECT CONSTITUTION]

STEP 14A of 19 — DUAL-HORIZON PREDICTION PERSISTENCE & EVALUATION (ml-service)

1. Migration `006_predictions.sql`: `ml_predictions` with `horizon text not null check (horizon in ('15min','1h'))`, `reference_candle_ts`, `target_candle_ts` (`t+15m` or `t+1h`), probabilities, predicted_close, 80% interval, confidence_score, tier, decision, `confluence json` (`hourly_prediction_id`, `hourly_direction`, `hourly_confidence`, `daily_trend`, `confluence_state`), gates, trade_setup, per_model, model_versions, `live_spread_at_prediction`, status (`PENDING`|`MATURED`|`VOID`|`SKIPPED`), actuals, outcome, abs_error_usd, trade_outcome, trade_pnl_usd.
   `UNIQUE(symbol, horizon, target_candle_ts, pipeline_version)`.
2. `POST /v1/predictions/run` `{ horizon: "15min"|"1h" | "due", reference_candle_ts }`:
   - On `:00` boundaries, run `"1h"` FIRST, then `"15min"` (so `"15min"` links to the freshly generated `"1h"` prediction!).
   - On `:15`, `:30`, `:45` boundaries, run `"15min"` (linking to the active `:00` `"1h"` prediction). Idempotent.
3. `POST /v1/predictions/evaluate`: matures any `PENDING` `15min` or `1h` prediction once its target candle is stored in `market_candles` (or aggregated for `1h`), using conservative intrabar SL-before-TP rules and real spread costs.
4. `GET /v1/predictions/latest?horizon=15min|1h|both`, `/v1/predictions/history?horizon=`, `/v1/predictions/stats?horizon=15min|1h&window=24h|7d|30d` (strictly MATURED rows only). Tests + CHANGELOG ("Step 14A").
```

#### PROMPT B (Google AI Studio — Gateway + UI)
```text
[Paste PROJECT CONSTITUTION]

STEP 14B of 19 — DUAL-HORIZON LIVE WORKFLOW & PREDICTION UI (gateway)
ml-service now exposes dual-horizon prediction endpoints (`horizon=15min|1h|both`). <paste schemas from ml-service/API.md>

1. Gateway candle-close workflow: after storing closed 15m candles in `runTick()`, call `/v1/predictions/evaluate`, then trigger `/v1/predictions/run` (`1h` + `15min` on `:00`; `15min` on `:15/:30/:45`). Broadcast WS `prediction_evaluated` and `prediction` (with `horizon`, `decision`, `tier`, `confidence_score` — Step 18 desktop notifications subscribe to this!).
2. Gateway endpoints: `GET /api/predictions/latest?horizon=15min|1h|both`, `/api/predictions/history`, `/api/predictions/stats`, `/api/predictions/models`, `/api/predictions/reliability`, `/api/predictions/config`.
3. Dashboard `PrimaryPredictionCard`:
   - **Horizon Mode Switcher**: **`15m` Forecast** | **`1H` Forecast** | **`Dual 15m + 1H` Split View**.
   - On `15m` view, prominently display a **Confluence Strip**: `[1H AI Forecast: BULLISH 68%] · [1D Daily Trend: BULLISH] · [Confluence: ALIGNED]` (or amber warning when `1H` opposes `15m`).
   - Shows BUY/SELL/NO_TRADE badge, Up/Neutral/Down probability bar, Reference vs Predicted Close, Expected Move ($/%), 80% Conformal Range, Confidence Score (with non-profit-probability disclaimer), live target countdown, and `DEMO / MODEL NOT TRAINED` banner when untrained.
   - `TradeSetupCard` adapts to active horizon (`15m` vs `1H` entry/SL/TP1-3/R:R/invalidation, or clear failed-gate reasons when `NO_TRADE`).
4. Chart & AI Predictions Page:
   - Chart shows active horizon's predicted range box, Entry/SL/TP lines, and past ✓/✗/○ markers.
   - AI Predictions page allows comparing **Live `15m` Accuracy vs Live `1H` Accuracy** side-by-side (24h / 7d / 30d matured stats, per-model breakdown, disagreement gauge, full history + CSV export). Tests + docs + CHANGELOG ("Step 14B").
```

#### VALIDATION GATE 14
| # | Check | Pass criteria |
|---|---|---|
| 14.1 | `:00` top-of-hour transition | `1h` prediction runs first, followed by `15min` prediction referencing that `1h` prediction ID |
| 14.2 | `:15 / :30 / :45` transitions | One `15min` prediction per close; previous `15min` matures automatically; `1h` matures at next `:00` |
| 14.3 | Horizon Switcher | Dashboard & AI Predictions page switch cleanly between `15m`, `1H`, and `Dual` views |

**Checkpoint:** tag `step-14` / `ml-step-14`.

---

### STEP 15 — Dual-Horizon Backtesting Engine (`15m`, `1H`, and `15m + 1H Confluence`) & UI

**WHERE:** Part A Local (`./ml-service`), Part B Google AI Studio
**GOAL:** Prove historical out-of-sample profitability after realistic spreads/slippage across three selectable strategies: **`15m` Standalone**, **`15m` Filtered by `1H` Forecast + `1D` Trend**, and **`1H` Standalone**.

#### PROMPT A (Local — `ml-service`) & PROMPT B (AI Studio)
- **15A (`ml-service`):** Build `app/backtest/engine.py` + migration `007_backtests.sql` (`ml_backtest_runs`). Runs strictly on out-of-sample `ml_oos_predictions` using Step 13 `decide()` and `trade_setup()`. Uses recorded historical OANDA `spread_close` per candle when available (else `ASSUMED_SPREAD_USD`), configurable slippage/commission, conservative SL-before-TP intrabar execution, and compares `15min` only vs `15min + 1h/1d confluence` vs `1h` only vs baselines at `1×`, `1.5×`, and `2×` trading costs. Endpoints: `POST /v1/backtests`, `GET /v1/backtests/{id}`, `/trades.csv`.
- **15B (AI Studio):** Proxy `/api/backtests` and build the **Backtesting** page with horizon/confluence mode selector, equity & drawdown curves, `15m` vs `15m+1H` vs `1H` vs baselines KPI comparison table, regime/session breakdown, cost-sensitivity matrix, and CSV trade export.

#### VALIDATION GATE 15
| # | Check | Pass criteria |
|---|---|---|
| 15.1 | Strategy comparison | You can directly compare `15m`, `15m + 1H/1D Confluence`, and `1H` net P/L, win rate, Sharpe, and drawdown on identical OOS periods |
| 15.2 | Cost realism | Real historical OANDA spreads used when present; doubling costs reduces net P/L monotonically |

**Checkpoint:** tag `step-15` / `ml-step-15`.

---

### STEP 16 — Daily Continuous Challenger Retraining (Mac/PC + Cloud Run Job), Drift & Model Performance

**WHERE:** Part A Local (`./ml-service`), Part B Google AI Studio
**GOAL:** Automated **daily continuous retraining** every trading day during the 17:00–18:00 NY market break—runnable locally on your MacBook/Windows PC or as a Cloud Run Job—with strict Champion/Challenger promotion gating and zero-downtime hot-reload.

#### PROMPT A (Local — `ml-service`)
```text
[Paste PROJECT CONSTITUTION]

STEP 16A of 19 — DAILY CONTINUOUS RETRAINING + CHAMPION/CHALLENGER GATE + DRIFT (ml-service)

1. DAILY RETRAINING PIPELINE (`python -m app.retrain --horizons 15min,1h --mode daily|full`):
   - Designed to run **every trading day at 17:05 America/New_York** (right after the 17:00 NY daily close while Gold is on its 60-minute daily break).
   - Migration `008_monitoring_retrain.sql`: `ml_retrain_runs(id uuid pk, started_at, finished_at, runner_host, horizon, status, challenger_metrics json, champion_metrics json, promoted boolean, promotion_reason text, models_trained json)`, `ml_drift_reports`, `ml_decision_config_history`.
   - Daily flow per horizon (`15min` and `1h`):
     a) Pull latest completed candles from shared Postgres up to today's 17:00 NY close; run feature & data integrity assertions.
     b) Train fresh Challenger models (XGBoost, LightGBM, LSTM, TCN — using Apple Silicon `mps` / `cuda` / multi-core CPU when run locally) on the sliding training window and calibrate on the newest validation window; fit Challenger Ensemble.
     c) **Champion/Challenger Promotion Gate**: score both the live Champion and new Challenger on the recent out-of-sample evaluation window + baseline benchmark.
        Promote Challenger (`is_champion=true`) ONLY IF:
        (i) Challenger beats baselines, AND
        (ii) Challenger validation log-loss / balanced accuracy improves on (or is within a tight non-degradation epsilon of) the current Champion (or Champion is older than `MAX_CHAMPION_AGE_DAYS=7`).
        Otherwise keep current Champion live and log `promoted=false` with exact metric comparison.
     d) Upload artifacts to `MODEL_ARTIFACT_URI` (`gs://...`), commit registry rows, and call `POST <ML_SERVICE_URL>/v1/models/reload` (`X-Service-Token`) so the 24/7 Cloud Run service hot-reloads the new Champion in <2s!

2. LOCAL + CLOUD SCHEDULING SCRIPTS (`ml-service/scripts/`):
   - `run_daily_retrain.sh` + macOS `launchd` plist template (`com.aurum.daily-retrain.plist`) for automatic daily MacBook execution.
   - `run_daily_retrain.ps1` + Windows Task Scheduler setup script (`register_windows_task.ps1`) for Windows PC execution.
   - `deploy_cloud_retrain_job.sh`: deploys the exact same image as a **Cloud Run Job** triggered by Cloud Scheduler (`5 17 * * 1-5` `America/New_York`) if no local run has already completed by 17:25 NY (idempotent daily lock in `ml_retrain_runs` so local and cloud never collide!).

3. DRIFT & PERFORMANCE API:
   - Daily PSI feature drift & live rolling accuracy/Brier monitor (`POST /v1/monitoring/drift/run`, `GET /v1/monitoring/drift/latest`).
   - `GET /v1/performance/models?horizon=15min|1h`, `GET /v1/retrain/history`, `PUT /v1/decision/config` (versioned threshold & confluence rules). Tests + docs + CHANGELOG ("Step 16A").
```

#### PROMPT B (Google AI Studio — Gateway + UI)
```text
[Paste PROJECT CONSTITUTION]

STEP 16B of 19 — MODEL PERFORMANCE, DAILY RETRAIN LOG & SETTINGS UI (gateway)
Proxy `/v1/performance/models`, `/v1/retrain/history`, `/v1/monitoring/drift/*`, `PUT /v1/decision/config`, and broadcast WS `models_reloaded` whenever a daily retrain promotes new weights.

1. **Model Performance Page**: Horizon selector (`15m` | `1H`), tabs for XGBoost, LightGBM, LSTM, TCN, and Ensemble (OOS vs Live 7d/30d metrics, reliability curves, top-25 feature importances), Feature Drift PSI panel, and **Daily Retraining & Champion/Challenger Log** (showing every daily 17:05 NY run, runner host [Mac/PC/Cloud], Challenger vs Champion score, and whether it was promoted or rejected).
2. **Settings Page**: Admin-editable Confidence thresholds, `1H` & `1D` Confluence rules (`BLOCK` | `DOWNGRADE` | `OFF`), Event-Risk window minutes, Risk % settings, and a "Shortcut: Backtest These Settings" button. Tests + docs + CHANGELOG ("Step 16B").
```

#### VALIDATION GATE 16
| # | Check | Pass criteria |
|---|---|---|
| 16.1 | Local daily retrain run | Running `scripts/run_daily_retrain.sh` on Mac trains `15m` & `1H` models, uploads to GCS, logs Champion/Challenger verdict, and hot-reloads Cloud Run `ml-service` |
| 16.2 | Gate protection | Artificially degraded Challenger is rejected by the gate (`promoted=false`), leaving the live Champion untouched |
| 16.3 | Collision safety | Daily lock prevents Cloud Run Job backup from re-running if your MacBook already completed today's 17:05 NY retrain |

**Checkpoint:** tag `step-16` / `ml-step-16`.

---

### STEP 17 — AI Market Analyst (Gemini Structured & Number-Verified Commentary)

**WHERE:** Google AI Studio (Gateway)
**GOAL:** Grounded analyst commentary explaining `15m` + `1H` predictions, `1D` Daily trend, market structure, and invalidation levels—with automated numeric & directional verification against computed outputs.

#### PROMPT
```text
[Paste PROJECT CONSTITUTION]

STEP 17 of 19 — AI MARKET ANALYST (gateway, Gemini API)

1. Build `server/ai_analyst/payload.ts` from real computed values only: live Bid/Ask/Spread, `15m/1H/4H/1D` indicators & structure, PDH/PDL & nearest S/R, regime, macro/event-risk status, and both the `15min` and `1h` ensemble forecasts + confluence state.
2. Call `GEMINI_MODEL` (`temperature: 0.2`, strict `responseSchema`: `{ market_structure, multi_timeframe_and_daily_bias, momentum_and_volume, volatility_and_spread, support_resistance, dual_horizon_rationale, invalidation, summary }`).
3. Verifier (`server/ai_analyst/verify.ts`): checks every number in Gemini's text against the input JSON payload and verifies direction matches `decision`. Retries once on violation; falls back to deterministic `template.ts` if still violated.
4. Persist once per candle in `ai_commentary` (`003_commentary.sql`, RLS enabled), expose `GET /api/commentary/latest`, push WS `commentary`, and render `AIMarketAnalystCard` on Dashboard. Tests + docs + CHANGELOG ("Step 17").
```

#### VALIDATION GATE 17
| # | Check | Pass criteria |
|---|---|---|
| 17.1 | Numeric grounding | 100% of numbers in commentary verify against payload JSON; injected fake level in unit test triggers template fallback |

**Checkpoint:** tag `step-17`.

---

### STEP 18 — Native MacBook (`.dmg`) & Windows (`.exe`) Desktop App (Tauri v2) + PWA

**WHERE:** Part A Google AI Studio (desktop-ready API/CORS/PWA support), Part B Local Workspace (Tauri v2 wrapper + GitHub Actions Mac & Windows installer builds)
**GOAL:** Run AURUM as a fast, native desktop application on **macOS (Apple Silicon & Intel `.dmg`)** and **Windows (`.exe` / `.msi`)**—plus installable mobile/desktop PWA—connected to your 24/7 Cloud Run backend, with native OS signal notifications and menu-bar/system-tray live Gold price.

#### PROMPT A (Google AI Studio — Desktop Readiness & PWA)
```text
[Paste PROJECT CONSTITUTION]

STEP 18A of 19 — DESKTOP CLIENT READINESS, NOTIFICATIONS & PWA (gateway + frontend)

1. Configurable Gateway URL in Frontend (`src/lib/connectionConfig.ts`):
   - On web/Cloud Run, default API base is `""` (same origin) and WS is `wss://<current-host>/ws`.
   - When running inside Tauri (`window.__TAURI_INTERNALS__` detected) or when `VITE_DEFAULT_API_BASE_URL` is set, use the configured Cloud Run Gateway URL (and allow changing/testing the Server URL in Settings -> Desktop Connection so the user can point the desktop app at Cloud Run 24/7 or `http://localhost:8080` anytime).
2. Server CORS (`server/api/cors.ts`): allow `CORS_ALLOWED_ORIGINS` plus Tauri desktop origins (`tauri://localhost`, `http://tauri.localhost`, `https://tauri.localhost`).
3. Signal Notification Hook (`src/hooks/useSignalAlerts.ts`):
   - Configurable alert rules in Settings: notify on new `15m` `BUY`/`SELL`, new `1H` `BUY`/`SELL`, minimum signal tier (`MODERATE`/`STRONG`), high-impact news warning, or `STALE` data.
   - Dispatches native OS notifications via Tauri Notification bridge when inside Tauri, or Web Notifications API in PWA/browser, plus optional subtle audio chime.
   - Pushes live XAU/USD price & active signal state to a window custom event `aurum:tray-update` so the Tauri Rust menu bar / system tray displays live Gold price (`XAU $2,654.20 · 15m BUY`).
4. Installable PWA: `public/manifest.webmanifest`, dark/gold app icons, service worker caching static assets ONLY (never cache `/api/*` or `/ws`). Tests + docs + CHANGELOG ("Step 18A").
```

#### PROMPT B (Local Workspace — Tauri v2 MacBook & Windows Native Packaging)
```text
[Paste PROJECT CONSTITUTION]

STEP 18B of 19 — TAURI v2 NATIVE MACOS & WINDOWS DESKTOP APP (exported gateway repo)

Add Tauri v2 (`src-tauri/`) wrapping the Vite React frontend (`dist/`) without altering web/Cloud Run builds:
1. Tauri v2 config (`src-tauri/tauri.conf.json`):
   - App title `AURUM — XAU/USD Terminal`, identifier `com.aurum.xauusd`, dark window background `#0B0E14`, default 1440×900 (min 1024×680), remember window size/position (`tauri-plugin-window-state`).
   - Enable `@tauri-apps/plugin-notification` for native macOS Notification Center & Windows Action Center trade alerts.
   - System Tray / macOS Menu Bar icon (`src-tauri/src/lib.rs`): listens to frontend `aurum:tray-update` IPC command to display live `XAU/USD` price in the macOS top menu bar / Windows tray tooltip, with quick menu actions ("Open Terminal", "Mute Alerts", "Quit").
   - Strict CSP allowing HTTPS/WSS connections only to the user's configured Cloud Run Gateway & localhost. Zero secrets bundled in the desktop binary.
2. Scripts in `package.json`: `desktop:dev` (`tauri dev`), `desktop:build` (`VITE_DEFAULT_API_BASE_URL=... tauri build`).
3. Cross-Platform Automated Installer Builder (`.github/workflows/desktop-release.yml`):
   - Matrix GitHub Actions workflow on `macos-latest` (builds universal/arm64 + x64 **`.dmg`** for MacBook) and `windows-latest` (builds **`.msi` and NSIS `.exe`** installer for Windows) whenever tag `desktop-v*` is pushed, attaching ready-to-download Mac & Windows installers to GitHub Releases.
4. Update `README.md` ("Installing & Building the MacBook and Windows App").
```

#### VALIDATION GATE 18
| # | Check | Pass criteria |
|---|---|---|
| 18.1 | MacBook native app (`npm run desktop:build`) | `.dmg` installs and launches native dark terminal window; macOS top menu bar shows live `XAU/USD` price from Cloud Run |
| 18.2 | Windows `.exe` / `.msi` build | GitHub Actions matrix builds both macOS `.dmg` and Windows `.exe`/`.msi` artifacts cleanly |
| 18.3 | Native OS trade alerts | New `15m` or `1H` signal triggers a native macOS / Windows notification banner |
| 18.4 | Binary secret scan | `strings` check on compiled desktop bundle confirms zero API keys or DB credentials inside client binary |

**Checkpoint:** tag `desktop-v0.9`.

---

### STEP 19 — Production Hardening, Full Google Cloud Go-Live & `v1.0.0` Release

**WHERE:** Both (AI Studio for Gateway + Local Workspace for `ml-service` & Desktop) + Google Cloud (`gcloud`)
**GOAL:** Harden security, deploy the complete locally-proven system (`aurum-gateway`, `aurum-ml`, GCS model bucket, Secret Manager, and Cloud Scheduler) to run 24/7 in Google Cloud, and point your Mac/Windows Desktop App to the live cloud URL.

#### PROMPT (Code Hardening before Cloud Deploy)
```text
[Paste PROJECT CONSTITUTION]

STEP 19 of 19 — PRODUCTION HARDENING & v1.0.0 CLOUD GO-LIVE. No contract-breaking changes.

1. Security: Helmet + strict CSP, rate limiting on `/api/*` and `/api/admin/*`, `npm audit` / `pip-audit`, automated CI bundle scanner failing builds if any secret env var or token pattern enters `dist/`, optional `APP_ACCESS_PASSWORD` login gate (HTTP-only signed cookie / Bearer header for Tauri desktop app) so only you can view your Cloud Run terminal URL.
2. Reliability & Cold-Start Elimination: graceful SIGTERM drain for HTTP, `/ws`, and OANDA stream; recommended Cloud Run production flags documented (`aurum-gateway --min-instances 1` when `OANDA_STREAM_ENABLED=true`; `aurum-ml --min-instances 1` or pre-candle warm-up ping at `:14/:29/:44/:59` so predictions publish within seconds of candle close).
3. Observability & Alerts: structured Cloud Logging JSON with trace IDs across gateway -> ml-service; Cloud Monitoring alerts for market-hours `STALE` > 5 min, missed `15m`/`1H` prediction, failed daily 17:05 NY retrain, or feature drift `ALERT`.
4. Testing & Documentation: Playwright smoke E2E tests, SQL index `EXPLAIN ANALYZE` review, backup/export script (`Parquet`/`CSV`), and complete `README.md`, `ARCHITECTURE.md`, `API.md`, `RUNBOOK.md` (daily retrain ops, OANDA/Twelve Data key rotation, desktop release workflow), `SECURITY.md`, and `CHANGELOG.md` (`v1.0.0`).
```

#### Cloud Go-Live Procedure (One Clean Pass After Local Steps 1–18 Pass)
1. **Create GCS Model Bucket & Sync Locally Trained Models:**
   ```bash
   gcloud storage buckets create gs://aurum-models-<project-id> --location=europe-west1 --uniform-bucket-level-access
   gcloud storage cp -r ./ml-service/artifacts/models/* gs://aurum-models-<project-id>/models/
   ```
2. **Store Secrets in Google Cloud Secret Manager:** `OANDA_API_TOKEN`, `OANDA_ACCOUNT_ID`, `TWELVE_DATA_API_KEY`, `DATABASE_URL`, `FINNHUB_API_KEY`, `FRED_API_KEY`, `GEMINI_API_KEY`, `ADMIN_TOKEN`, `INTERNAL_CRON_SECRET`, `ML_SERVICE_TOKEN`.
3. **Deploy `aurum-ml` (Python FastAPI) to Cloud Run:**
   ```bash
   cd ./ml-service
   gcloud run deploy aurum-ml --source . --region europe-west1 --memory 1Gi --cpu 1 --min-instances 0 --max-instances 2 \
     --set-env-vars "MODEL_ARTIFACT_URI=gs://aurum-models-<project-id>/models"
   ```
4. **Deploy `aurum-gateway` (Node + React) to Cloud Run:**
   ```bash
   cd ../gateway
   gcloud run deploy aurum-gateway --source . --region europe-west1 --allow-unauthenticated --memory 512Mi --cpu 1 \
     --min-instances 1 --no-cpu-throttling --max-instances 2 --timeout 3600 \
     --set-env-vars "NODE_ENV=production,SCHEDULER_MODE=external,MARKET_DATA_PROVIDER=oanda,OANDA_STREAM_ENABLED=true,ML_SERVICE_URL=https://<aurum-ml-url>"
   ```
5. **Create Cloud Scheduler 1-Minute Tick (+ Optional 17:25 NY Backup Retrain Job):**
   ```bash
   gcloud scheduler jobs create http aurum-tick --location europe-west1 --schedule "* * * * *" \
     --http-method POST --uri "https://<aurum-gateway-url>/internal/cron/tick" \
     --headers "X-Cron-Secret=<INTERNAL_CRON_SECRET>" --attempt-deadline 120s
   ```
6. **Switch Your Desktop App & Daily Retrain Script to Cloud:**
   - In `ml-service/.env` locally, set `MODEL_ARTIFACT_URI=gs://aurum-models-<project-id>/models` and `ML_SERVICE_URL=https://<aurum-ml-url>` so your MacBook's daily 17:05 NY retrain pushes winning weights straight to Cloud Run.
   - In your installed **AURUM MacBook / Windows Desktop App** → **Settings → Desktop Connection**, switch Server URL from `http://localhost:8080` to `https://<aurum-gateway-url>`.

#### VALIDATION GATE 19 — Final Go-Live Checklist
- [ ] All `vitest`, `pytest`, and Playwright tests pass in GitHub Actions CI
- [ ] Zero secrets in web bundle or Tauri `.dmg`/`.exe` installers
- [ ] Both Cloud Run services (`aurum-gateway` and `aurum-ml`) pass `/api/diagnostics/selftest` in production
- [ ] Daily 17:05 NY retraining pushes to GCS and hot-reloads Cloud Run `aurum-ml` without dropping connections
- [ ] MacBook `.dmg` and Windows `.exe` apps connect to live Cloud Run URL, stream OANDA Bid/Ask prices, and fire native OS alerts
- [ ] 7-day unattended cloud run: 0 duplicate candles, 0 duplicate `15m`/`1H` predictions, all elapsed predictions `MATURED` (or `VOID`/`SKIPPED`)

**Checkpoint:** tag `v1.0.0`.

---

## 8. Appendix

### 8.1 Quick Validation SQL Queries
```sql
-- 1. Verify zero duplicate candles across 15min and 1d (must return 0 rows)
SELECT symbol, timeframe, timestamp, COUNT(*) FROM market_candles GROUP BY 1,2,3 HAVING COUNT(*) > 1;

-- 2. Verify OHLC & spread integrity (must return 0)
SELECT COUNT(*) FROM market_candles
WHERE high < GREATEST(open, close) OR low > LEAST(open, close) OR high < low OR (spread_close IS NOT NULL AND spread_close < 0);

-- 3. Compare live 15min vs 1h matured directional accuracy over last 14 days
SELECT horizon, outcome, COUNT(*)
FROM ml_predictions
WHERE status = 'MATURED' AND created_at > NOW() - INTERVAL '14 days'
GROUP BY 1, 2 ORDER BY 1, 2;

-- 4. Inspect recent daily 17:05 NY Challenger retraining & promotion decisions
SELECT started_at, runner_host, horizon, promoted, promotion_reason
FROM ml_retrain_runs ORDER BY started_at DESC LIMIT 10;
```

### 8.2 Monthly Infrastructure Cost Estimate
| Component | Setup | Est. Monthly Cost |
|---|---|---|
| **OANDA Market Data** | Free Practice (or Live) account — streaming Bid/Ask + tick volume + history | **$0** |
| **Twelve Data (Fallback)** | Free tier (800 credits/day standby) | **$0** |
| **Finnhub + FRED** | Free API tiers | **$0** |
| **PostgreSQL (Supabase / Neon)** | Free tier (~200–400 MB for 5 yrs of 15m + 1d candles & predictions) | **$0** |
| **Cloud Storage + Scheduler** | Model artifacts (<2 GB) + 1-min tick job | **~$0.05 – $0.50** |
| **Cloud Run (`gateway` + `ml-service`)** | Scale-to-zero + pre-close warm ping: **~$1–$5/mo**; Always-on `min-instances=1` for 24/5 OANDA tick stream: **~$12–$25/mo** | **$1 – $25** (configurable) |
| **Daily Retraining** | Free on your MacBook/Windows PC (pushes weights to GCS), or ~$1–$3/mo via Cloud Run Job | **$0 – $3** |
| **Tauri Mac & Windows Desktop App** | Built via GitHub Actions | **$0** |
