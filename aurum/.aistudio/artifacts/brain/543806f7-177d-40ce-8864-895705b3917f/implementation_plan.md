# AURUM — Step 1: Application Foundation

AURUM is an institutional quantitative analysis and prediction terminal dedicated exclusively to **XAU/USD** (Gold vs. US Dollar) across dual **15min** and **1h** forecast horizons. Step 1 builds the production foundation: the strict TypeScript gateway server, PostgreSQL core schema with advisory-locked migrations, admin-gated diagnostics self-test, shared API contracts, and the responsive dark terminal interface with strict data-honesty guarantees.

---

### User Review & Critical Decisions

> [!IMPORTANT]
> The decisions below reflect your confirmed preferences from our setup questions and will guide this Step 1 build.

- **Confirmed — Database Connectivity**: Configure the gateway for an external PostgreSQL database supplied later via `DATABASE_URL` (Supabase/Neon Supavisor transaction-pooler compatible). The server starts cleanly without database credentials and reports an honest `NOT_CONFIGURED` database status until connected.
- **Confirmed — Configurable Gateway Base URL**: Expose an editable Gateway API Base URL setting in the Settings view (persisted in `localStorage`, defaulting to same-origin) so the typed API client is ready for the future Tauri desktop wrapper right away.
- **Confirmed — Typography & Terminal Density**: Use a precision quant typographic system pairing **Inter** for compact institutional UI clarity with **JetBrains Mono** and strict `tabular-nums` for clocks, latencies, version stamps, and numerical readouts.
- **Runtime Alignment Note**: The single Express server will honor `PORT` (defaulting to `3000` in development preview and `8080` in production/Cloud Run) while serving the React frontend and `/api/*` on the same HTTP server, ready for WebSocket `/ws` attachment in Step 3.

---

### 1. Overview & Core Concept

- **What It Does**: Establishes the full-stack gateway and terminal shell for AURUM. Users can inspect real-time gateway health, database connectivity, migration status, provider configuration readiness, and execute transactional database integrity self-tests—while unbuilt future modules (live feeds, charting, ML ensembles, backtesting) display explicit, transparent **"Planned — Step N"** roadmaps with zero fabricated figures.
- **Target Audience / Persona**: Quantitative traders, financial ML engineers, and system operators monitoring and validating an institutional XAU/USD analytics pipeline on desktop monitors, future Tauri windows, or mobile screens.
- **Key Value**: Enforces strict data honesty, strict schema integrity (OHLCV sanity and UTC timestamp alignment constraints enforced directly in PostgreSQL), and zero-leak secret hygiene from day one so every subsequent step builds on a verifiable, additive contract.

---

### 2. User Experience & Visual Design

- **Key User Flows**:
  1. **Launch & System Overview (Dashboard)**: Opening AURUM displays the fixed navigation rail, live UTC + local clocks, `"XAU/USD · 15m + 1H"` instrument header, active provider indicator, and live `data_status` pill. The main viewport anchors on the live **System Health** panel (gateway uptime, version, database latency, migrations applied, active provider) paired with honest **"Planned — Step N"** module cards for upcoming price feeds, streaming, technical analysis, and ML predictions.
  2. **Exploring Future Quantitative Workspaces**: Switching to **Technical Analysis**, **AI Predictions**, **Backtesting**, or **Model Performance** presents clear architectural readiness views detailing what each step introduces, explicit data-honesty notices (including the reminder that `confidence_score` is a composite score and not probability of profit), and direct navigation to Settings when prerequisites are unconfigured.
  3. **Configuration & Diagnostics (Settings)**: Operators can configure and test a custom Gateway API Base URL (or reset to same-origin), review the **Provider & Secret Configuration** readiness table (OANDA primary, Twelve Data fallback, PostgreSQL, Gemini API, Admin Token — strictly boolean configured/not-configured states with setup instructions), and run the **Diagnostics Self-Test** by entering their `X-Admin-Token` (stored only in `sessionStorage` for the active browser session) to verify config loading, DB connection, migrations, and rolled-back candle constraint checks.

- **Visual Identity & Theme**:
  - *Aesthetic Direction*: Precision institutional financial terminal—restraint-first, crisp 1px borders, high legibility, zero decorative clutter, zero fake tickers or pulsing eye-candy dots.
  - *Color Palette & Mood*:
    - `--bg-canvas`: `#0B0E14` (60% dominant obsidian terminal canvas)
    - `--bg-surface`: `#151A23` (sidebar, top header, footer structural chrome)
    - `--bg-card`: `#1B2230` (30% single-elevation flat panels with subtle hairline borders `#242D3D`)
    - `--accent-gold`: `#D4AF37` (10% precision accent for active navigation, primary actions, XAU/USD brand identity)
    - `--semantic-bullish`: `#00C087` (nominal/passed/configured states, always paired with explicit text labels)
    - `--semantic-bearish`: `#F6465D` (failed/error/unhealthy states, paired with explicit text labels)
    - `--text-primary`: `#FFFFFF` & `--text-muted`: `#A0A7B4`
  - *Typography & Hierarchy*: **Inter** (Regular 400, SemiBold 600) for compact terminal prose, headings, and navigation; **JetBrains Mono** with `font-variant-numeric: tabular-nums` for UTC/local clocks, latencies, HTTP status codes, and diagnostic check timings.
  - *Component Styling & Layout*: Single-elevation flat containers with crisp 1px borders (never nested cards within cards, never thick left accent stripes). Desktop uses a fixed `240px` left sidebar + top status header + scrollable main viewport + persistent footer disclaimer (`"Quantitative analysis tool — not financial advice."`). Mobile adapts cleanly to a compact bottom navigation bar (`≤ 15%` viewport height) and stacked responsive grids.

- **Interactive Feedback & Motion**:
  - Crisp 150ms hover and state transitions (`opacity` / `transform` / color settling) respecting `prefers-reduced-motion`.
  - Explicit loading skeletons during health/config fetches, clear actionable error states when the gateway URL is unreachable or admin token is rejected, and instant copy/feedback states on self-test execution and gateway URL updates.

---

### 3. Key Product Decisions & Trade-Offs

- **Decision 1: Strict Zero-Fabrication & Graceful Unconfigured Boot**
  - *Chosen Approach*: Missing environment secrets (`DATABASE_URL`, `OANDA_API_TOKEN`, `TWELVE_DATA_API_KEY`, `GEMINI_API_KEY`, `ADMIN_TOKEN`) never crash startup; the gateway boots cleanly, exposes boolean readiness via `/api/system/config-status`, and surfaces `NOT_CONFIGURED` honestly across API and UI.
  - *Why*: Lets operators deploy, inspect the terminal, validate endpoints, and wire secrets incrementally without dummy data or startup loops.
  - *Alternatives Considered*: Failing fast on missing env vars (blocks iterative deployment and preview) or returning mock health/price data (violates data honesty constitution).

- **Decision 2: Database-Enforced Financial Invariants & Advisory-Locked Migrations**
  - *Chosen Approach*: Encode symbol lock (`XAU/USD`), timeframe lock (`15min` / `1d`), OHLC geometric checks (`high >= greatest(open, close)`, `low <= least(open, close)`), positive price checks, and UTC timestamp boundary alignment directly as PostgreSQL `CHECK` constraints, plus Row Level Security (no public policies) on all five core tables. Migrations execute sequentially under `pg_advisory_lock`.
  - *Why*: Prevents corrupted candles, duplicate bars, or accidental public Supabase REST exposure even if an upstream caller has a bug; advisory locks guarantee safe concurrent startup across Cloud Run replicas.
  - *Alternatives Considered*: Application-only validation (vulnerable to direct DB writes or race conditions).

- **Decision 3: Rolled-Back Transactional Self-Tests**
  - *Chosen Approach*: The `POST /api/diagnostics/selftest` endpoint executes real 15min and 1d inserts, duplicate-key rejection checks, and invalid-OHLC/unaligned-timestamp constraint checks inside explicit `BEGIN ... SAVEPOINT ... ROLLBACK` transactions.
  - *Why*: Verifies live PostgreSQL schema enforcement end-to-end while guaranteeing zero test rows are ever persisted in production tables.
  - *Alternatives Considered*: Inserting and deleting synthetic rows (leaves sequence/audit side effects or risks orphaned data on crash).

---

### 4. Technical Architecture & Data Strategy *(Technical Reference)*

- **Architecture & Component Diagram**:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  CLIENT LAYER (React + TypeScript + Tailwind CSS — Web / Future Tauri)     │
│                                                                            │
│  ┌─────────────────────┐   ┌────────────────────────────────────────────┐  │
│  │ Navigation Chrome   │   │ Active Terminal View                       │  │
│  │ · Left Rail (Desk)  │   │ · Dashboard (SystemHealth + Planned Cards) │  │
│  │ · Bottom Bar (Mob)  │   │ · Technical Analysis (Planned — Step 4/5)  │  │
│  │ · Top Bar (XAU/USD, │   │ · AI Predictions (Planned — Step 6+)       │  │
│  │   UTC/Local Clocks, │   │ · Backtesting (Planned — Step 8+)          │  │
│  │   Provider, Status) │   │ · Model Performance (Planned — Step 9+)    │  │
│  │ · Footer Disclaimer │   │ · Settings (Gateway URL, Config Status,    │  │
│  └──────────┬──────────┘   │   Diagnostics Self-Test Runner)            │  │
│             └──────┬───────┴─────────────────────┬──────────────────────┘  │
│                    │                             │                         │
│                    ▼                             ▼                         │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │ Typed API Client (configurable baseUrl from localStorage;            │  │
│  │ shared Envelope / Status / Candle contracts; sessionStorage admin    │  │
│  │ token passed via X-Admin-Token only on diagnostics calls)            │  │
│  └─────────────────────────────────┬────────────────────────────────────┘  │
└────────────────────────────────────┼───────────────────────────────────────┘
                                     │ HTTP / JSON (/api/*)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  GATEWAY SERVER (Node.js 20 + Express + Strict TypeScript)                 │
│                                                                            │
│  ┌─────────────────────────┐   ┌────────────────────────────────────────┐  │
│  │ Config & Redacting Log  │   │ REST API Layer & Middleware            │  │
│  │ · Zod env validation    │   │ · ok() / fail() envelope builders      │  │
│  │ · configStatus booleans │   │ · XAU/USD symbol guard (HTTP 400)      │  │
│  │ · Secret redaction      │   │ · Timing-safe X-Admin-Token &          │  │
│  └────────────┬────────────┘   │   X-Cron-Secret auth middleware        │  │
│               │                │ · GET /api/market/health               │  │
│               │                │ · GET /api/system/config-status        │  │
│               │                │ · GET /api/market/{price,candles,      │  │
│               │                │   status,history} -> 501 Step 2 stubs  │  │
│               │                │ · POST /api/diagnostics/selftest       │  │
│               │                └───────────────────┬────────────────────┘  │
│               │                                    │                       │
│               ▼                                    ▼                       │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │ Database & Diagnostics Core (pg Pool, max 5, 10s statement_timeout)  │  │
│  │ · Advisory-locked migration runner (schema_migrations_gateway)       │  │
│  │ · Base parameterized repositories                                    │  │
│  │ · Transactional self-test suite (zero rows persisted)                │  │
│  └─────────────────────────────────┬────────────────────────────────────┘  │
└────────────────────────────────────┼───────────────────────────────────────┘
                                     │ TLS / Parameterized SQL (when configured)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  EXTERNAL POSTGRESQL (Supabase / Neon — RLS Enabled, No Public Policies)   │
│  · market_candles · market_snapshot · ingestion_runs                       │
│  · data_quality_events · provider_usage · schema_migrations_gateway        │
└────────────────────────────────────────────────────────────────────────────┘
```

- **Data Model & State**:
  - **Core Persisted Tables (Migration `001_market_core.sql`)**:
    - `market_candles`: Completed `XAU/USD` `15min` and `1d` bars with UTC open timestamp, OHLC (`numeric(12,5)`), optional real `spread_close`, optional `volume`/`volume_type`, `data_source`, unique `(symbol, timeframe, timestamp)`, positive/OHLC/alignment check constraints, and descending timestamp index.
    - `market_snapshot`: Single-row `XAU/USD` ephemeral state holding latest price, bid/ask, spread + `spread_is_assumed`, forming candle OHLCV, `data_status`, and provider/fetch timestamps.
    - `ingestion_runs`: Audit trail for `poll`, `candle_close`, `backfill`, `gap_repair`, and `stream` runs with candle counts, credit usage, errors, and JSONB cursor.
    - `data_quality_events`: Structured anomaly tracking (`MISSING_CANDLE`, `REJECTED_CANDLE`, `DUPLICATE_CANDLE`, `REVISION`, `SUSPECT_MOVE`, `STALE_DATA`, `PROVIDER_ERROR`, `PROVIDER_FAILOVER`) with a unique partial index preventing duplicate open `MISSING_CANDLE` records.
    - `provider_usage`: Daily per-provider request and credit counters.
  - **Shared Contracts**: Strict TypeScript types and constants (`SYMBOL = "XAU/USD"`, `PREDICTION_HORIZONS = ["15min", "1h"]`, `TIMEFRAMES = ["15min", "1h", "4h", "1d"]`, exact `DataStatus`, `ModelStatus`, `Decision`, `SignalTier`, `Candle`, `WsMessage`, and `ApiEnvelope`).

- **Interactive Component & State Mapping**:
  - **Top Bar**: 1-second interval timer updating synchronized UTC and browser-local clocks; displays active provider and live `data_status` pulled from gateway health state.
  - **Dashboard -> SystemHealth**: Fetches `GET /api/market/health` on mount and via manual Refresh button; transitions cleanly across loading skeleton, live telemetry, and unreachable-gateway error states.
  - **Settings -> Gateway URL Control**: Validates `http:`/`https:` origin or empty relative path, persists to `localStorage`, updates the shared API client base URL, and triggers immediate health/config re-validation.
  - **Settings -> Diagnostics Self-Test Runner**: Reads/stores `X-Admin-Token` in `sessionStorage` only (with Show/Hide and Clear actions), sends `POST /api/diagnostics/selftest`, and renders itemized pass/fail/skipped diagnostics with latency and error feedback.

- **Security Safeguards**:
  - All provider keys, database credentials, Gemini API keys, and admin/cron secrets remain strictly in server-side environment variables and are redacted automatically from server logs and error responses.
  - Admin and cron endpoints verify `X-Admin-Token` and `X-Cron-Secret` on the server using constant-time comparison, and fail closed (`NOT_CONFIGURED` / `UNAUTHORIZED`) when unconfigured or mismatched.
  - Every database query is strictly parameterized, all five core PostgreSQL tables enable Row Level Security with zero public policies to block anonymous REST access, and client-side Gateway URL inputs validate URL schemes (`http:` / `https:` only).

- **Verification & Documentation Scope**:
  - Automated `vitest` suite covering Zod config parsing and secret redaction, `ok()`/`fail()` envelope structure and symbol validation, admin/cron auth middleware, and lexical migration ordering.
  - Full project documentation (`README.md`, `API.md`, `CHANGELOG.md`, and `.env.example`) plus Step 2/Step 3 module stub READMEs.
