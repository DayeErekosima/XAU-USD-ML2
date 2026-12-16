# AURUM (XAU/USD) — Personal How-To Manual & Living Project Tracker

> **Purpose of this document**
> - **[BUILD_PLAN.md](./BUILD_PLAN.md)** holds the technical prompts we feed to Google AI Studio and the coding agent.
> - **THIS FILE (`HOW_TO_GUIDE.md`)** is **your personal operator manual and progress tracker**.
> - It tells you **where you are right now**, **what to click or run next**, and **how to set up and run the entire project from scratch on any MacBook or Windows PC**.
> - **Living Document Rule:** Every time we complete a step or change a design decision, we update the **Progress Tracker** and **Design Changelog** in Section 0 so this guide never goes stale.

---

## 0. 📍 Live Progress Tracker ("Where Am I & Where Do I Go Next?")

* **Current Mode:** **Local-First Build** (run & verify everything locally on your machine first; deploy to Google Cloud Run at the very end in Step 19 when ready to go live 24/7).
* **Current Position:** **`[x]` Steps 0–14 ALL COMPLETE & LIVE! Trained `15m`, `1H` & `1D` AI Gold Terminal Running End-to-End on `http://localhost:3000`!**
* **Immediate Next Action:** Open `http://localhost:3000` to view your live Gold stream, clean `EMA 9` + Purple `ML path` cone chart, Right-Hand `AnalysisSidebar`, and **AI Predictions** ledger! Whenever you're ready later, remaining optional polish steps are Steps 15–19 (Backtesting UI, Daily Auto-Retrain Scheduler, Gemini Analyst, Mac/Windows Tauri Desktop App & Cloud Go-Live).

### Master Step Checklist

| Status | Step | Where | Milestone | Completed / Notes |
| :---: | :---: | :--- | :--- | :--- |
| `[x]` | **0** | Your Machine | OANDA Practice API + Supabase Session Pooler + `./aurum/.env` verified | OANDA live XAU/USD + Supabase connected (2026-12-15) |
| `[x]` | **1** | AI Studio → `./aurum` | App shell (6 pages), config loader, Postgres migrations (`001`), self-test | 18/18 Vitest + 5/5 Live DB Self-Tests + RLS PASS (2026-12-15) |
| `[x]` | **2** | AI Studio → `./aurum` | OANDA primary + Twelve Data fallback, candle validation, 3–5 yr local backfill | 35/35 Vitest + 9/9 Self-Tests PASS; **74,999 `15m` + 4,999 `1D`** candles in 78s (2026-12-15) |
| `[x]` | **3** | AI Studio → `./aurum` | Live Dashboard, OANDA sub-second Bid/Ask stream, `15m/1H/4H/1D` chart, `/ws` | Live on `http://localhost:3000` (2026-12-15) |
| `[x]` | **4** | Local (`./aurum`) | Local Market Data Verification & Soak Report (**Task 1 Complete Locally**) | Verified & combined into Steps 3–4 (2026-12-15) |
| `[x]` | **5** | Local (`./ml-service`) | Python FastAPI ML service + `15m/1H/4H/1D` indicators (incl. tick-volume VWAP/OBV) | 5/5 no-look-ahead pytest PASS; live on port `8001` (2026-12-15) |
| `[x]` | **6** | AI Studio → `./aurum` | Connect Gateway ↔ local `ml-service` + clean Chart + Right Analysis Sidebar | 69/69 Vitest + 0 TS errors PASS; live on `http://localhost:3000` (2026-12-15) |
| `[x]` | **7** | Local (`./ml-service`) | Candlestick patterns, swings, S/R + PDH/PDL zones, `15m/1H/4H/1D` alignment, regimes | Live snapshot verified (2026-12-15) |
| `[x]` | **8** | AI Studio → `./aurum` | Market Structure UI, 4-Timeframe Matrix (incl. Daily trend) & Right Sidebar | Combined in Steps 6+8+9 PASS (2026-12-15) |
| `[x]` | **9** | AI Studio → `./aurum` | Economic Calendar (Finnhub) & Macro Yields (FRED) + ±30m News Lockout Filter | Migration `002_context` applied; add keys in `.env` anytime (2026-12-15) |
| `[x]` | **10–13** | Local (`./ml-service`) | **Option A ML Pipeline:** `TCN-GRU + LightGBM` (`15m`/`1H`) + `LightGBM` (`1D`) + Confluence & Trade Setups | 8/8 pytest PASS; all 3 horizons trained, saved & promoted (`15m` OOS dir_acc `51.48%` vs `48.34%` baseline, `1H` & `15m` beat prior log-loss) (2026-12-15) |
| `[x]` | **14** | Both (Local) | Automated live `15m` & `1H` predictions, candle-close evaluator & Live Chart ML Cone / TP / SL | Migration `004_predictions` applied; live end-to-end on `http://localhost:3000` (2026-12-15) |
| `[ ]` | **11** | Local (`./ml-service`) | XGBoost & LightGBM (`15m` & `1H`), probability calibration, local model registry & hot-reload | Saves to `./ml-service/artifacts/models` locally |
| `[ ]` | **12** | Local (`./ml-service`) | PyTorch LSTM & TCN (`15m` & `1H`, Apple Silicon `mps` / Windows `cuda` / CPU) | |
| `[ ]` | **13** | Local (`./ml-service`) | Dual Ensembles (`15m` + `1H`), **`1H` + `1D` → `15m` Confidence Confluence** & Trade Setups | |
| `[ ]` | **14** | Both (Local) | Automated live `15m` & `1H` predictions, candle-close evaluator & Horizon Switcher UI | |
| `[ ]` | **15** | Both (Local) | Backtesting Engine (`15m`, `1H`, and `15m + 1H Confluence` with real spreads) & UI | |
| `[ ]` | **16** | Both (Local) | **Daily 17:05 NY Challenger Retraining** (Mac/Windows auto-scheduler), Drift & Performance UI | |
| `[ ]` | **17** | AI Studio → `./aurum` | AI Market Analyst (Gemini structured commentary across `15m`, `1H` & `1D`, number-checked) | |
| `[ ]` | **18** | Both (Local) | **Native MacBook (`.dmg`) & Windows (`.exe`) Desktop App (Tauri v2)** + PWA + OS Alerts | Connects to `localhost:3000` (or Cloud URL later) |
| `[ ]` | **19** | Google Cloud | **Production Hardening & Cloud Go-Live** (Cloud Run 24/7, GCS model sync, Cloud Scheduler) | Final step when ready to run 24/7 in the cloud |

*(Legend: `[x]` Done · `[>]` In Progress · `[ ]` To Do)*

### Design & Decision Changelog

| Date | Version | Change Summary |
| :--- | :--- | :--- |
| 2026-12-12 | `v1.0` | Initial 18-step hybrid plan (React/Node aurum in AI Studio + Python FastAPI ML service + Postgres, Twelve Data, 15m only). |
| 2026-12-15 | `v2.0` | Upgraded to **OANDA Primary** (free live Bid/Ask streaming, tick volume, 2-min backfill) + Twelve Data fallback; **Dual Prediction Horizons (`15m` + `1H`)** with **`1H` forecast + `1D` Daily trend feeding `15m` confidence**; **Daily 17:05 NY Challenger Retraining**; **Tauri v2 MacBook & Windows Desktop App**. Kept Gold (`XAU/USD`) over V75 due to real order-flow edge vs RNG. |
| 2026-12-15 | `v2.1` | Switched execution order to **100% Local-First (Steps 1–18)** so everything builds, backfills, trains, and runs as a desktop/web app locally first without cloud setup friction; moved **Cloud Run 24/7 Go-Live** to **Step 19**. Added this living `HOW_TO_GUIDE.md`. |

---

## 1. 💻 Setting Up From Scratch on Any Device (MacBook or Windows PC)

If you ever buy a new MacBook, switch to a Windows desktop, or want to replicate this entire system on a second machine, follow this section top-to-bottom.

### 1.1 Folder Structure on Disk

Everything lives inside one parent workspace folder (`GOLD PREDICTOR`):

```text
GOLD PREDICTOR/
├── BUILD_PLAN.md              # Technical prompts & architecture spec
├── HOW_TO_GUIDE.md            # THIS FILE — your step-by-step manual & tracker
├── prompts/                   # Ready-to-paste prompts for Google AI Studio
│   └── STEP_01_AI_STUDIO.md
├── aurum/                   # Node.js + Express + React + Tauri app (Port 8080)
│   ├── .env                   # Your private aurum keys (NEVER commit to GitHub)
│   └── src-tauri/             # Added in Step 18 for native .dmg / .exe app
└── ml-service/                # Python 3.11 FastAPI ML & Training service (Port 8001)
    ├── .env                   # Your private ML service config (NEVER commit to GitHub)
    └── artifacts/models/      # Trained XGBoost, LightGBM, LSTM & TCN weight files
```

### 1.2 Install Required Software (One-Time Per Computer)

#### On macOS (MacBook Apple Silicon or Intel)
Open **Terminal** and run:
```bash
# 1. Install Homebrew (skip if already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. Install Git, Node.js 20, Python 3.11, and PostgreSQL client tools
brew install git node@20 python@3.11 libpq
brew link --overwrite node@20

# 3. Verify versions
node -v        # Should be v20.x or v22.x
npm -v
python3.11 --version
git --version
```
*(Only needed later when we reach **Step 18** for the native MacBook `.dmg` desktop app)*:
```bash
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

#### On Windows 10 / 11
Open **PowerShell (Admin)** and run:
```powershell
# 1. Install Git, Node.js 20 LTS, and Python 3.11
winget install Git.Git
winget install OpenJS.NodeJS.LTS
winget install Python.Python.3.11

# 2. Close & reopen PowerShell, then verify
node -v
python --version
git --version
```
*(Only needed later when we reach **Step 18** for the native Windows `.exe` desktop app)*:
```powershell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
winget install Rustlang.Rustup
```

### 1.3 Choose Your PostgreSQL Database (For Local Mode)

You have two great options while running locally—pick whichever you prefer:

* **Option A — Free Supabase / Neon Cloud Postgres (Recommended even for local dev):**
  * **Why:** Takes 2 minutes, requires zero database software running on your laptop, and **if you open this project on a second computer, all 100,000 backfilled Gold candles and predictions are already there automatically.**
  * Go to [supabase.com](https://supabase.com) → **New Project** → save your database password → click **Connect** (top bar) → copy the **Transaction Pooler (port 6543)** or **Session Pooler (port 5432)** URI string (`postgresql://postgres.[ref]:[password]@...pooler.supabase.com:6543/postgres`).
* **Option B — 100% Offline Local PostgreSQL on Your Machine:**
  * **macOS:** `brew install postgresql@16 && brew services start postgresql@16 && createdb aurum`
    → Your `DATABASE_URL` is `postgresql://localhost:5432/aurum` (note: in local non-SSL Postgres, set `DB_SSL=false` in `.env`).
  * **Docker (Mac or Windows):**
    ```bash
    docker run --name aurum-postgres -e POSTGRES_PASSWORD=aurum_local_pw -e POSTGRES_DB=aurum -p 5432:5432 -v aurum_pgdata:/var/lib/postgresql/data -d postgres:16
    ```
    → Your `DATABASE_URL` is `postgresql://postgres:aurum_local_pw@localhost:5432/aurum`.

---

## 2. 🔑 Accounts, Keys & Your Two Local `.env` Files

### 2.1 Checklist of Keys (When You Need Each One)

| Credential | Needed By | How to Get It |
| :--- | :---: | :--- |
| **`OANDA_API_TOKEN` & `OANDA_ACCOUNT_ID`** | **Step 2 (Now)** | Log in to OANDA → copy your Account ID (e.g. `101-001-XXXXXXX-001`) → go to **Manage API Access** → **Generate** Personal Access Token. |
| **`DATABASE_URL`** | **Step 1 (Now)** | From Supabase (**Connect** button) or local Postgres (`postgresql://...`). |
| **`ADMIN_TOKEN` & `ML_SERVICE_TOKEN`** | **Step 1 & 5** | Generate right on your laptop by running `openssl rand -hex 32` twice in Terminal. |
| **`FINNHUB_API_KEY`** | **Step 9** | Free key at [finnhub.io](https://finnhub.io) (powers economic news lockout). |
| **`FRED_API_KEY`** | **Step 9** | Free key at [fred.stlouisfed.org/docs/api/api_key.html](https://fred.stlouisfed.org/docs/api/api_key.html) (powers US 10Y Real Yields & Dollar data). |
| **`GEMINI_API_KEY`** | **Step 17** | Free key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (powers AI Market Analyst commentary). |
| **`TWELVE_DATA_API_KEY`** | *Optional* | Free backup key at [twelvedata.com](https://twelvedata.com) (only used if OANDA ever goes down). |

### 2.2 Test Your OANDA Key Before Starting (30 Seconds)
Run this in your Terminal (replace `YOUR_TOKEN`—use `api-fxtrade.oanda.com` if using a Live account instead of Practice/Demo):
```bash
curl -H "Authorization: Bearer YOUR_TOKEN" \
  "https://api-fxpractice.oanda.com/v3/instruments/XAU_USD/candles?granularity=M15&count=2&price=MBA"
```
If it prints JSON containing `"instrument":"XAU_USD"` and two candles with `mid`, `bid`, `ask`, and `volume`, your OANDA feed is ready!

### 2.3 Exact Local `aurum/.env` Template
Once Step 1 is downloaded into `./aurum`, create `./aurum/.env` with these values:

```env
# --- Core Server ---
NODE_ENV=development
PORT=3000
ADMIN_TOKEN=paste_first_openssl_rand_hex_32_here
INTERNAL_CRON_SECRET=local_dev_cron_secret

# --- Local Scheduler & Live Streaming (No Cloud Scheduler needed locally!) ---
SCHEDULER_MODE=internal
POLL_INTERVAL_SECONDS=15
OANDA_STREAM_ENABLED=true

# --- Market Data (OANDA Primary + Twelve Data Optional Fallback) ---
MARKET_DATA_PROVIDER=oanda
MARKET_DATA_FALLBACK_PROVIDER=twelvedata
OANDA_ENV=practice
OANDA_ACCOUNT_ID=101-001-XXXXXXX-001
OANDA_API_TOKEN=paste_your_oanda_token_here
TWELVE_DATA_API_KEY=
TWELVE_DATA_PLAN=free
ASSUMED_SPREAD_USD=0.30
BACKFILL_YEARS=3

# --- PostgreSQL Database ---
DATABASE_URL=paste_your_supabase_or_local_postgres_url_here

# --- Python ML Service (Used from Step 6 onward) ---
ML_SERVICE_URL=http://localhost:8001
ML_SERVICE_TOKEN=paste_second_openssl_rand_hex_32_here

# --- Macro, News & AI Analyst (Used in Steps 9 & 17) ---
FINNHUB_API_KEY=
FRED_API_KEY=
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
```

### 2.4 Exact Local `ml-service/.env` Template (Used from Step 5 onward)
When we create `./ml-service` in Step 5, create `./ml-service/.env`:

```env
ENV=development
LOG_LEVEL=INFO
DATABASE_URL=paste_exact_same_postgres_url_as_aurum_here
SERVICE_TOKEN=paste_exact_same_ML_SERVICE_TOKEN_as_aurum_here
MODEL_ARTIFACT_URI=./artifacts/models
ASSUMED_SPREAD_USD=0.30
ASSUMED_SLIPPAGE_USD=0.10
```

---

## 3. 🔄 How Our Build Loop Works (AI Studio + This Local Workspace)

Because some steps build the **React + Node Gateway** (in Google AI Studio) and other steps build the **Python ML Engine** (right here locally):

### Routine A — For "Google AI Studio" Steps (Steps 1, 2, 3, 6, 8, 9, 14B, 15B, 16B, 17, 18A)
1. **Sync Setup (One-Time in Step 1):** After AI Studio generates Step 1, click the **GitHub icon ("Save to GitHub")** in the top-right of AI Studio to push to a private repo (e.g., `aurum-gateway`), then clone it once into `./aurum`:
   ```bash
   cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR"
   git clone https://github.com/<your-username>/aurum-gateway.git aurum
   ```
   *(Prefer not using GitHub sync yet? Just click **Download ZIP** in AI Studio and unzip into `./aurum`—keep your `./aurum/.env` file!)*
2. **Each Subsequent AI Studio Step:**
   * Copy the ready-to-paste prompt from `prompts/STEP_XX_AI_STUDIO.md` (or [BUILD_PLAN.md](./BUILD_PLAN.md)) into the **same** Google AI Studio *Build* app.
   * Click **Save to GitHub** in AI Studio, then run `git pull` inside `./aurum` (or tell me `"I updated aurum"` and I will pull, run `npm install && npm test`, start the server, and verify the gate for you!).

### Routine B — For "Local Python / Tauri" Steps (Steps 5, 7, 10, 11, 12, 13, 14A, 15A, 16A, 18B)
* You don't even leave this chat. Just say **`"Build Step 5"`** (etc.).
* I will write the Python/Tauri code directly inside `./ml-service` (or `./aurum/src-tauri`), run all automated tests, verify it live against your local database, and check off the step in **Section 0** of this guide.

---

## 4. 🚀 Step-by-Step Operator Playbook (Beginnings to Cloud Go-Live)

Follow these steps in exact numerical order. Do not jump ahead until the **"How you know it passed"** check succeeds.

---

### PHASE A — LOCAL MARKET DATA FOUNDATION (Steps 1–4)

#### Step 1: App Shell, Database Migrations & Diagnostics Self-Test
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:**
  1. Open [prompts/STEP_01_AI_STUDIO.md](./prompts/STEP_01_AI_STUDIO.md), copy the entire file, and paste it into a new **Google AI Studio → Build** project.
  2. Export/clone the generated project into `./aurum`.
  3. Create `./aurum/.env` using the template in **Section 2.3** above.
  4. In Terminal:
     ```bash
     cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/aurum"
     npm install
     npm test
     npm run dev
     ```
* **How you know it passed:**
  * Open `http://localhost:3000`. All 6 pages open in dark/gold theme with zero fake numbers.
  * Go to **Settings → Diagnostics**, paste your `ADMIN_TOKEN`, click **Run Self-Test** → every check shows **PASS** (proving Postgres tables & RLS were created automatically).

#### Step 2: OANDA Market Data Engine, Validation & 3–5 Year Backfill
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:**
  1. Paste **Project Constitution + Step 2 Prompt** (from [BUILD_PLAN.md](./BUILD_PLAN.md)) into AI Studio.
  2. Sync/pull into `./aurum`, then run `npm install && npm test && npm run dev`.
  3. Open `http://localhost:3000` → **Settings → Market Data** → enter `ADMIN_TOKEN` → click **Start Backfill**.
* **How you know it passed:**
  * Within ~1–2 minutes, OANDA backfills **3+ years of `15min` Gold candles (~75,000+ bars)** and **10 years of `1D` Daily candles (~2,600 bars)** into your Postgres database.
  * `http://localhost:3000/api/market/price` returns real live Gold Bid, Ask, Mid price, live spread, and tick volume.

#### Step 3: Live Dashboard, Real-Time OANDA Stream & Interactive Chart
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:**
  1. Paste **Constitution + Step 3 Prompt** into AI Studio → sync to `./aurum`.
  2. Ensure `OANDA_STREAM_ENABLED=true` is in `./aurum/.env`, then restart `npm run dev`.
* **How you know it passed:**
  * Open `http://localhost:3000` during Gold trading hours: the top status badge turns green **`LIVE`**, Bid/Ask/Spread tick in sub-seconds without refreshing, both the **15m** and **1H** countdown rings tick down, and the TradingView candlestick chart switches smoothly across **`15m` | `1H` | `4H` | `1D`** with tick-volume bars underneath.

#### Step 4: Local Market Data Verification & Soak Report (Task 1 Complete Locally!)
* **Where:** Local (`./aurum`)
* **What you do:**
  1. Leave `npm run dev` running locally across several 15-minute candle closes (and across the 17:00–18:00 NY daily break if possible).
  2. Check **Settings → Market Data → Data Quality / Soak Report** (if needed, paste the Step 4 soak-report prompt in AI Studio to add the summary view).
* **How you know it passed:**
  * Zero duplicate candles in Postgres, zero invalid OHLC bars, closed 15m candles lock into `HistoricalData` automatically within seconds of `:00/:15/:30/:45`, and scheduled NY breaks/weekends are never mislabelled as missing data.

---

### PHASE B — PYTHON TECHNICAL & MULTI-TIMEFRAME ENGINE (Steps 5–9)

#### Step 5: Python FastAPI ML Service & `15m/1H/4H/1D` Indicator Engine
* **Where:** Local Workspace (`./ml-service`) — *Tell Antigravity: `"Build Step 5"`*
* **What you do:**
  1. Make sure `./ml-service/.env` exists (Section 2.4) with the exact same `DATABASE_URL` and `SERVICE_TOKEN` (`= ML_SERVICE_TOKEN` in `aurum/.env`).
  2. Start the Python service in a **second terminal window**:
     ```bash
     cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service"
     python3.11 -m venv .venv
     source .venv/bin/activate      # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt -r requirements-dev.txt
     pytest
     uvicorn app.main:app --reload --port 8001
     ```
* **How you know it passed:**
  * All `pytest` no-look-ahead tests pass, and `http://localhost:8001/v1/health` returns `OK` with your exact Gold candle count from Postgres.

#### Step 6: Connect Gateway ↔ Python ML Service + Technical Analysis UI & Overlays
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:**
  1. Paste **Constitution + Step 6 Prompt** into AI Studio → sync to `./aurum` → run `npm run dev` (keep Python `uvicorn` running on port `8001` in Terminal 2).
* **How you know it passed:**
  * Open **Technical Analysis** page: Trend, Momentum, Volatility, and **OANDA Tick Volume (Session VWAP, OBV, RVOL)** load across `15m`, `1H`, `4H`, and `1D`.
  * Toggle **EMA, Bollinger Bands, Supertrend, Session VWAP, RSI, and MACD** on the main Candlestick Chart.

#### Step 7: Price Action Patterns, Swings, S/R + PDH/PDL Zones, 4-TF Daily Alignment & Regimes
* **Where:** Local Workspace (`./ml-service`) — *Tell Antigravity: `"Build Step 7"`*
* **What you do:** Run `pytest` inside `./ml-service` (`uvicorn --reload` reloads automatically).
* **How you know it passed:** All pattern, swing-lag, and 4-timeframe (`15m`, `1H`, `4H`, `1D`) no-look-ahead tests pass; `/v1/analysis/mtf` and `/v1/analysis/levels` return real S/R clusters, Previous Day High/Low (`PDH`/`PDL`), and market regime states.

#### Step 8: Market Structure, 4-Timeframe Matrix & Regime UI
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:** Paste **Constitution + Step 8 Prompt** into AI Studio → sync to `./aurum`.
* **How you know it passed:** Technical Analysis page displays the **4-Timeframe Matrix (`15m` | `1H` | `4H` | `1D Daily`)**, Regime strip, clickable candlestick pattern detections, and shaded Supply/Demand + S/R + PDH/PDL zones on the chart.

#### Step 9: Gold Macro & High-Impact News Context (Finnhub + FRED) + Event-Risk Lockout
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:**
  1. Add your free `FINNHUB_API_KEY` and `FRED_API_KEY` to `./aurum/.env`.
  2. Paste **Constitution + Step 9 Prompt** into AI Studio → sync to `./aurum` → restart `npm run dev`.
* **How you know it passed:** Dashboard shows upcoming high-impact US news (CPI, NFP, FOMC) with a live countdown, TA page shows US 10Y Real Yields & Dollar sparklines, and `/api/context/event-risk` flags ±30 min news lockout windows.

---

### PHASE C — DUAL-HORIZON (`15m` + `1H`) AI MODELS & CONFLUENCE (Steps 10–14)

#### Step 10: Leak-Proof Dual-Horizon Dataset, Features, Labels & Walk-Forward Baselines
* **Where:** Local Workspace (`./ml-service`) — *Tell Antigravity: `"Build Step 10"`*
* **What you do:**
  ```bash
  cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service"
  source .venv/bin/activate
  pytest
  python -m app.research.run_baselines --horizon 15min
  python -m app.research.run_baselines --horizon 1h
  ```
* **How you know it passed:** Leakage guard tests pass 100%, and `reports/baselines_<date>.md` prints your honest baseline accuracy bar for both `15m` and `1H` after spread/slippage costs.

#### Step 11: Train XGBoost & LightGBM (`15m` & `1H`) + Local Artifact Registry + Hot-Reload
* **Where:** Local Workspace (`./ml-service`) — *Tell Antigravity: `"Build Step 11"`*
* **What you do:**
  ```bash
  python -m app.train --horizon 15min --model xgb --walk-forward --register
  python -m app.train --horizon 15min --model lgbm --walk-forward --register
  python -m app.train --horizon 1h --model xgb --walk-forward --register
  python -m app.train --horizon 1h --model lgbm --walk-forward --register
  ```
* **How you know it passed:** Trained artifacts save locally to `./ml-service/artifacts/models/`, out-of-sample metrics vs baselines print clearly in `reports/`, and `GET /v1/models` lists your trained models.

#### Step 12: Train PyTorch LSTM & TCN Deep Learning Models (`15m` & `1H`)
* **Where:** Local Workspace (`./ml-service`) — *Tell Antigravity: `"Build Step 12"`*
* **What you do:**
  ```bash
  python -m app.train --horizon 15min --model lstm --walk-forward --register
  python -m app.train --horizon 15min --model tcn --walk-forward --register
  python -m app.train --horizon 1h --model lstm --walk-forward --register
  python -m app.train --horizon 1h --model tcn --walk-forward --register
  ```
  *(Automatically uses your MacBook's Apple Silicon `mps` GPU or Windows NVIDIA `cuda` GPU for fast local training!)*
* **How you know it passed:** All 4 model families (`XGB`, `LGBM`, `LSTM`, `TCN`) are registered and compared side-by-side on identical walk-forward folds.

#### Step 13: Dual Ensembles (`15m` + `1H`), `1H`+`1D` → `15m` Confidence Confluence & Trade Setups
* **Where:** Local Workspace (`./ml-service`) — *Tell Antigravity: `"Build Step 13"`*
* **What you do:** Fit both ensembles and inspect `reports/ensemble_confluence_<date>.md` + test `POST /v1/predictions/preview?horizon=15min` and `1h`.
* **How you know it passed:** Report proves out-of-sample lift from combining the 4 models and filtering/boosting `15m` signals with the `1H` prediction + `1D` Daily trend; trade setups return valid Entry, SL, TP1–TP3, R:R, and invalidation rules.

#### Step 14: Live Automated `15m` & `1H` Predictions, Evaluator & Dashboard Horizon Switcher
* **Where:** Step 14A Local (`./ml-service`) → Step 14B AI Studio (`./aurum`)
* **What you do:**
  1. Tell Antigravity `"Build Step 14A"` (creates `ml_predictions` & evaluation endpoints).
  2. Paste **Constitution + Step 14B Prompt** into AI Studio → sync to `./aurum`.
* **How you know it passed:**
  * At the next `:00` candle close, a new **`1H` prediction** and **`15m` prediction** appear automatically on the Dashboard.
  * You can toggle the primary prediction card between **`15m` Forecast**, **`1H` Forecast**, and **`Dual 15m + 1H` View**, see the `1H` + `1D` Confluence badge right inside the `15m` card, and watch previous predictions automatically score themselves (`MATURED` ✓/✗) 15 and 60 minutes later!

---

### PHASE D — BACKTESTING, DAILY RETRAINING, GEMINI ANALYST & DESKTOP APP (Steps 15–18)

#### Step 15: Backtesting Engine & Backtesting UI (`15m` vs `15m + 1H Confluence` vs `1H`)
* **Where:** Step 15A Local (`./ml-service`) → Step 15B AI Studio (`./aurum`)
* **What you do:** Build 15A locally, then paste 15B in AI Studio and sync. Open the **Backtesting** page and run backtests comparing `15m Standalone`, `15m + 1H/1D Confluence`, and `1H Standalone` using real recorded OANDA spreads.
* **How you know it passed:** Equity curve, max drawdown, profit factor, Sharpe ratio, and trade CSV export all match out-of-sample records with zero look-ahead.

#### Step 16: Automated Daily 17:05 NY Challenger Retraining + Drift Monitor + Performance UI
* **Where:** Step 16A Local (`./ml-service`) → Step 16B AI Studio (`./aurum`)
* **What you do:**
  1. Build 16A locally and test a daily retrain run manually once:
     ```bash
     cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service"
     ./scripts/run_daily_retrain.sh
     ```
  2. Enable automatic daily 17:05 NY scheduling on your machine:
     * **On MacBook:** `cp scripts/com.aurum.daily-retrain.plist ~/Library/LaunchAgents/ && launchctl load ~/Library/LaunchAgents/com.aurum.daily-retrain.plist`
     * **On Windows:** `powershell -ExecutionPolicy Bypass -File .\scripts\register_windows_task.ps1`
  3. Paste Step 16B in AI Studio → sync to `./aurum`.
* **How you know it passed:** Every trading day at 17:05 NY (during Gold's daily break), your machine trains fresh `15m` and `1H` Challenger models, compares them against the live Champion, hot-reloads `ml-service` (`POST /v1/models/reload`) if the Challenger wins, and shows the full history on the **Model Performance** page.

#### Step 17: AI Market Analyst (Gemini Number-Verified Commentary)
* **Where:** Google AI Studio *Build* → sync to `./aurum`
* **What you do:** Ensure `GEMINI_API_KEY` is set in `./aurum/.env`, paste **Constitution + Step 17 Prompt** in AI Studio, and sync to `./aurum`.
* **How you know it passed:** Dashboard displays concise, institutional analyst commentary explaining the active `15m` & `1H` forecasts, `1D` trend, S/R levels, and invalidation triggers—with 100% of numbers verified against real model outputs.

#### Step 18: Native MacBook (`.dmg`) & Windows (`.exe`) Desktop App (Tauri v2) + PWA
* **Where:** Step 18A AI Studio (`./aurum`) → Step 18B Local (`./aurum/src-tauri`)
* **What you do:**
  1. Paste Step 18A in AI Studio → sync to `./aurum`.
  2. Tell Antigravity `"Build Step 18B"` to add the Tauri v2 native desktop shell and GitHub Actions cross-platform installer workflow.
  3. Build and launch your native desktop app locally:
     ```bash
     cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/aurum"
     # Test live in native desktop window (connected to local http://localhost:3000):
     VITE_DEFAULT_API_BASE_URL=http://localhost:3000 npm run desktop:dev

     # Build installable MacBook .dmg (or Windows .exe on Windows):
     VITE_DEFAULT_API_BASE_URL=http://localhost:3000 npm run desktop:build
     ```
* **How you know it passed:**
  * Install the generated `.dmg` into macOS `/Applications` (or `.exe` on Windows—GitHub Actions builds both Mac and Windows installers automatically when you push tag `desktop-v0.9`!).
  * Live Gold price (`XAU $...`) appears right in your **macOS top menu bar / Windows system tray**, and native OS notification banners pop up whenever a `15m` or `1H` trade signal triggers!

---

### PHASE E — GOING LIVE 24/7 IN GOOGLE CLOUD (Step 19 — Only When Ready!)

Up through Step 18, everything runs locally on your MacBook/PC for **$0 cloud compute cost**. Whenever you are happy with live performance and want AURUM running **24/7 even when your laptop is closed**:

#### Step 19: Production Hardening & One-Pass Google Cloud Go-Live
1. **Run Step 19 Hardening** (CSP headers, rate limits, optional `APP_ACCESS_PASSWORD` login lock so your cloud terminal URL is private to you).
2. **Create Cloud Storage Model Bucket & Upload Your Local Trained Models:**
   ```bash
   gcloud storage buckets create gs://aurum-models-<project-id> --location=europe-west1 --uniform-bucket-level-access
   gcloud storage cp -r "./ml-service/artifacts/models/*" gs://aurum-models-<project-id>/models/
   ```
   *(Update `MODEL_ARTIFACT_URI=gs://aurum-models-<project-id>/models` in `ml-service/.env` so your daily MacBook retraining script automatically pushes new weights straight to the cloud!)*
3. **Deploy `aurum-ml` (Python) to Cloud Run:**
   ```bash
   cd "./ml-service"
   gcloud run deploy aurum-ml --source . --region europe-west1 --memory 1Gi --cpu 1 --min-instances 0 --max-instances 2
   ```
4. **Deploy `aurum-gateway` (Node + React) to Cloud Run:**
   ```bash
   cd "../aurum"
   gcloud run deploy aurum-gateway --source . --region europe-west1 --allow-unauthenticated --memory 512Mi --cpu 1 --min-instances 1 --no-cpu-throttling
   ```
   *(Use `--min-instances 1` if you want 24/5 continuous OANDA sub-second streaming, or `--min-instances 0` with `OANDA_STREAM_ENABLED=false` for near-$0 scale-to-zero mode.)*
5. **Create the 1-Minute Cloud Scheduler Job** (hits `POST https://<aurum-url>/internal/cron/tick` with `X-Cron-Secret`) + optional backup Cloud Run Job for 17:25 NY daily retraining when your laptop is off.
6. **Point Your MacBook / Windows Desktop App to Live Cloud:**
   * Open the installed **AURUM Desktop App** → **Settings → Desktop Connection** → paste your `https://aurum-gateway-...run.app` URL → click **Save & Test**. Your desktop app now streams 24/7 from the cloud!

---

## 5. 🖥️ Everyday Cheat Sheet (Running Locally & Moving Devices)

### Daily Local Startup (2 Terminals)

**Terminal 1 — Gateway & UI (`http://localhost:3000`):**
```bash
cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/aurum"
npm run dev
```

**Terminal 2 — Python ML Service (`http://localhost:8001`, from Step 5+):**
```bash
cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service"
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8001
```

Then open **`http://localhost:3000`** in your browser—or launch the **AURUM** app from your Mac Dock / Windows Start Menu!

### Moving to Another Device in 5 Minutes
1. Install Git, Node 20, and Python 3.11 on the new computer (**Section 1.2**).
2. Clone your repository (or copy the `GOLD PREDICTOR` folder).
3. Copy over your two private `.env` files (`aurum/.env` and `ml-service/.env`)—and `./ml-service/artifacts/models` if you haven't set up GCS yet.
4. Run `npm install` in `aurum/` and `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` in `ml-service/`.
5. If using Supabase/Neon for `DATABASE_URL`, all your historical Gold candles, predictions, and backtests appear immediately with zero re-backfill needed!
