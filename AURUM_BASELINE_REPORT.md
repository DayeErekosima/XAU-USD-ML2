# AURUM Baseline Report (Phase 0)

**Generated**: `2026-12-16`  
**Audit Mode**: Read-only discovery (zero application code modified)  
**Scope**: XAU/USD exclusively (`aurum/` Node/TypeScript Gateway + `ml-service/` Python FastAPI ML Service + Supabase PostgreSQL)

---

## 1. Repository & Codebase Map (Verified Paths)

| Logical Component | Actual Verified Path | Notes / Path Discrepancy vs. Prompt |
|---|---|---|
| **Gateway Entrypoint & Scheduler** | [`aurum/server/index.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/index.ts) | Mounts Express `/api`, WebSocket `/ws`, 15s ingestion scheduler, OANDA stream, `onCandleClosed` hook |
| **Gateway Config & Secrets** | [`aurum/server/config/env.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/config/env.ts) | Zod-validated env vars; `AUTO_TRADE_ON_BOOT` defaults `false`, `OANDA_ENV` defaults `practice` |
| **Gateway REST API & ML Proxies** | [`aurum/server/api/routes.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/api/routes.ts) | Market, context, analysis, predictions, backtest, retrain, and `/api/execution/*` routes |
| **Market Data Ingestion** | [`aurum/server/market_data/`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/market_data/ingestion.ts) | OANDA v20 primary + Twelve Data fallback; batched `UNNEST` inserts into `market_candles` |
| **Macro & Economic Calendar** | [`aurum/server/context/service.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/context/service.ts), [`finnhub.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/context/finnhub.ts), [`fred.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/context/fred.ts) | Persists `economic_events` & `macro_observations`; FRED configured, Finnhub API key currently unset |
| **OANDA Practice Auto-Trader** | [`aurum/server/execution/oandaDemoTrader.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts) | Prompt listed `aurum/oandaDemoTrader.ts` — actual path is `aurum/server/execution/oandaDemoTrader.ts` |
| **Gateway DB Migrations** | `aurum/migrations/gateway/001_market_core.sql`, `002_context.sql`, `003_demo_executions.sql` | All tables have RLS enabled with zero public policies |
| **Frontend UI** | `aurum/src/pages/` (`DashboardPage`, `TechnicalAnalysisPage`, `PredictionsPage`, `BacktestingPage`, `ModelPerformancePage`, `SettingsPage`) | React 19 + Vite 8 + Tailwind CSS 4 + Lightweight Charts 5 + Recharts 3 |
| **ML Service Entrypoint** | [`ml-service/app/main.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/main.py) | FastAPI `:8001`, startup migrations, champion cache load, in-process 17:05 NY Mon–Fri retrain loop |
| **ML Config** | [`ml-service/app/config.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/config.py) | `ASSUMED_SPREAD_USD=0.30`, `ASSUMED_SLIPPAGE_USD=0.10`, `MODEL_ARTIFACT_URI=./artifacts/models` |
| **Candle Loading & Aggregation** | [`ml-service/app/data/candles.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/data/candles.py) | Strictly causal `aggregate_candles(df_15m, "1h"|"4h"|"1d")` (`bucket_end <= as_of_utc`) |
| **Indicators & Regime** | [`ml-service/app/indicators/engine.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/indicators/engine.py), [`ml-service/app/structure/regime.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/structure/regime.py) | Deterministic TA indicators + 5-state regime classifier (`SIDEWAYS`, `TRENDING_BULLISH`, `TRENDING_BEARISH`, `LOW_VOLATILITY`, `HIGH_VOLATILITY`) |
| **M15 Execution Triggers** | [`ml-service/app/structure/sniper_triggers.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/structure/sniper_triggers.py) | Prompt listed `ml-service/app/ml/sniper_triggers.py` — actual path is `app/structure/sniper_triggers.py` |
| **Feature & Label Engineering** | [`ml-service/app/ml/features.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/features.py) | 74 features (`1H`) / 69 (`1D`) + cost-aware 3-class labels (`theta = max(cost_rt, 0.25 * ATR_14)`) |
| **Models & Registry** | [`lgbm_model.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/lgbm_model.py), [`tcn_gru_model.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/tcn_gru_model.py), [`registry.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/registry.py) | Dual-head LightGBM + Causal TCN-GRU Hybrid; SHA-256 verified artifacts under `ml-service/artifacts/models/` |
| **Decision Engine** | [`ml-service/app/ml/decision.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/decision.py) | `build_decision_and_setup` (standalone `1h`/`1d`) + `build_two_stage_decision` (`1H Bias -> 15m Sniper`) |
| **Inference & Predictions API** | [`ml-service/app/api/models.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py), [`ml-service/app/api/predictions.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/predictions.py) | Prompt listed `app/ml/models.py` & `app/ml/predictions.py` — actual paths are under `app/api/` |
| **Training & Daily Retraining** | [`ml-service/app/train.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/train.py), [`ml-service/app/retrain.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/retrain.py) | Prompt listed `app/ml/train.py` — actual path is `ml-service/app/train.py` |
| **Backtesting Engine** | [`ml-service/app/ml/backtest.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/backtest.py), [`ml-service/app/api/backtest.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/backtest.py) | Chronological simulation; auto-enables monthly LightGBM walk-forward when `days > 30` |
| **ML DB Migrations** | `ml-service/migrations/ml/001_init.sql` through `005_backtests_and_retrain.sql` | All tables have RLS enabled |
| **Test Suites** | `ml-service/tests/` (2 files, 8 tests); `aurum/tests/` (18 files, 69 tests) | Verified in Section 4 below |

---

## 2. End-to-End Execution Pipeline (19-Step Trace)

```mermaid
flowchart TD
    A["1. OANDA v20 Poll (15s) + Pricing Stream\naurum/server/market_data/ingestion.ts"] --> B["2. Completed 15m/1d Candle Inserted\nSupabase: market_candles"]
    B --> C["3. onCandleClosed('15min') Hook\naurum/server/index.ts:189"]
    C --> D["4. OandaDemoTrader.checkAndExecuteLatest()\nPOST http://127.0.0.1:8001/v1/predictions/run?horizon=both"]
    D --> E["5. evaluate_pending_predictions()\nml-service/app/api/predictions.py:119"]
    E --> F["6. Load 1d (320) & Aggregate 15m -> 1h\nml-service/app/data/candles.py"]
    F --> G["7. build_feature_matrix()\n74 features (1H) + causal 1D merge_asof"]
    G --> H["8. 1H Ensemble Inference\nLGBM (0.5087) + TCN-GRU (0.4913)"]
    H --> I["9. 15m Stage-2 Trigger Evaluation\nVWAP_PULLBACK | FVG_RETRACEMENT + RSI anti-chase"]
    I --> J["10. build_two_stage_decision()\n1H p_dir >= 54% + regime != SIDEWAYS + JSD <= 0.35"]
    J --> K["11. Persist to ml_predictions\nReturn JSON over HTTP to Node Gateway"]
    K --> L{"12. Auto-Trade ON &\nBUY/SELL + Idempotent?"}
    L -- No --> M["Log SKIPPED / NO_SIGNAL"]
    L -- Yes --> N["13. Fetch OANDA Practice NAV & Open Positions\nCheck 6% Daily Loss Breaker & Max 1 Position"]
    N --> O["14. Size Units (oz) & Submit MARKET FOK\nwith GTC stopLossOnFill + takeProfitOnFill (TP1)"]
    O --> P["15. Audit in demo_trade_executions"]
```

### Python ↔ Node.js Integration Boundaries
1. **Gateway → ML Service (HTTP + `X-Service-Token`)**:
   - `aurum/server/ml_client/index.ts`: `/v1/health`, `/v1/indicators/*`, `/v1/analysis/*`.
   - `aurum/server/api/routes.ts` (`proxyMlJson`): `/v1/predictions/*`, `/v1/models`, `/v1/models/reload`, `/v1/backtest/*`, `/v1/retrain/*`.
   - `aurum/server/execution/oandaDemoTrader.ts`: `POST /v1/predictions/run?horizon=both` on every closed `15min` candle when `enabled === true`.
2. **Shared Database (Supabase PostgreSQL)**:
   - Gateway writes `market_candles`, `market_snapshot`, `economic_events`, `macro_observations`, `demo_trade_executions`.
   - ML Service reads `market_candles` read-only and owns `ml_models`, `ml_ensembles`, `ml_experiments`, `ml_predictions`, `ml_backtests`, `ml_retrain_runs`.

---

## 3. Baseline Configuration & Recorded Performance

### 3.1 Active Model Champions (`reports/option_a_training_v20261215_1946.json`)

| Horizon | Version | Architecture & Weights | Usable Train Pool | Holdout Reserved | OOS Samples | OOS Dir Acc | OOS Bal Acc | OOS Log-Loss (Prior) | OOS Brier | OOS MAE / RMSE | Conformal q80 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`1h`** | `v20261215_1946` | `LGBM (50.87%)` + `TCN-GRU (49.13%)` | `17,661` bars (`2023-10-17` → `2026-11-30`) | `238` bars (`>= 2026-12-01`) | `6,357` | **`51.61%`** *(prev `49.46%`, EMA `50.32%`)* | `38.43%` | **`1.0873`** *(prior `1.0998`)* | `0.6589` | `$10.39` / `$16.22` | `±$13.04` |
| **`1d`** | `v20261215_1946` | `LGBM (100%)` | `4,941` bars (`2008-12-10` → `2026-11-30`) | `8` bars (`>= 2026-12-01`) | `1,776` | `50.92%` *(prev `48.38%`, EMA `53.08%`)* | `35.27%` | `1.1026` *(prior `1.1000`)* | `0.6694` | `$22.60` / `$38.50` | `±$17.07` |
| **`15min`** *(retired)* | `v20261215_1659` | `LGBM (50.34%)` + `TCN-GRU (49.66%)` | `74,134` bars | — | — | `51.48%` | `38.31%` | `1.0884` | — | `$5.07` | `±$6.53` |

### 3.2 Baseline Live Decision & Execution Settings
- **Stage 1 Gate**: `min_hourly_directional_prob = 0.54` (`p_dir = max(p_up, p_down) / (p_up + p_down)`), `max_disagreement (JSD) = 0.35`.
- **Regime Filter**: `regime != "SIDEWAYS"` (`LOW_VOLATILITY` currently allowed).
- **Stage 2 Triggers (`DEFAULT_SNIPER_TRIGGERS`)**: `{"VWAP_PULLBACK", "FVG_RETRACEMENT"}` + anti-chase `15m RSI` (`<68` BUY / `>32` SELL).
- **SL / TP**: `15m` structural anchor bounded `[0.6, 1.5] × ATR_15m` (fallback `1.0 × ATR_15m`); `TP1 = max(1.2 × ATR_1h, 1.8 × SL_dist)`.
- **Position Sizing**: `risk_pct` configurable `1%–3%` (default `3%`), max 1 open `XAU_USD` position, `6%` daily NAV loss circuit breaker, Practice-only lock.
- **Costs (`ml-service/app/config.py`)**: `ASSUMED_SPREAD_USD = $0.30` + `2 × ASSUMED_SLIPPAGE_USD ($0.10)` = **`$0.50/oz`** round-trip (or `spread_close + $0.20` when `spread_close` is present).
- **Exit Policy**: Backtest closes at `SL`, `TP1`, or **`max_hold_bars_15m = 8` (2 hours)**; live OANDA submits **`GTC`** `SL`/`TP1` with **no time stop**.

### 3.3 Recorded Baseline Backtest Metrics (From Prior Verified Runs)

| Run | Mode | Triggers | Odds | Trades | Win Rate | Net P&L | Gross (Before Costs) | Costs | PF | Max DD | Sharpe | Avg Hold / MAE / MFE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **30d WF** | Zero-lookahead WF (`LGBM`) | `VWAP + FVG` | `54%` | `43` | `46.5%` | `+$3,540` | — | — | `1.52` | `13.2%` | — | Not yet tracked |
| **30d WF** | Zero-lookahead WF (`LGBM`) | `VWAP + FVG` | `56%` | `20` | `65.0%` | `+$5,361` | — | — | `3.71` | `6.2%` | — | Not yet tracked |
| **14d Dec Holdout** | Champion `v20261215_1946` | All 4 (refined) | `54%` | `14` | `42.9%` | `+$1,288` | `+$1,560` | `$272` | `1.54` | `11.54%` | `0.75` | Not yet tracked |
| **180d WF** | Zero-lookahead WF (`LGBM`) | All 4 (refined) | `54%` | `403` | `37.7%` | `-$4,748` | `+$1,214` | `$5,962` | `0.88` | `74.62%` | `-0.40` | Not yet tracked |
| **180d WF** | Zero-lookahead WF (`LGBM`) | All 4 (refined) | `56%` | `204` | `39.2%` | `-$553` | `+$4,097` | `$4,650` | `0.98` | `53.50%` | `+0.16` | Not yet tracked |

*(Note: 180-day Walk-Forward specifically with the newly locked `VWAP + FVG` subset has not yet been run; it will serve as the exact Phase 6 master benchmark baseline.)*

---

## 4. Environment Protection & Baseline Test Results

- **Git Status**: **Not a Git repository** (`fatal: not a git repository`). Before Phase 1 modifies any code, a rollback snapshot (e.g. initializing Git with a baseline commit or creating a timestamped backup archive) should be approved.
- **Dependencies**:
  - Python 3.11.16 (`ml-service/requirements.txt`): `fastapi==0.115.6`, `uvicorn==0.34.0`, `SQLAlchemy==2.0.36`, `psycopg==3.2.3`, `pandas==2.2.3`, `numpy==2.2.1`, `scikit-learn==1.6.0`, `scipy==1.14.1`, `lightgbm==4.5.0`, `torch==2.6.0`.
  - Node (`aurum/package.json`): `react@^19.0.1`, `express@^4.21.2`, `vite@^8.3.0`, `vitest@^5.1.2`, `lightweight-charts@^5.4.0`, `recharts@^3.11.3`, `pg@^8.23.1`, `ws@^8.23.2`, `zod@^4.6.7`.
- **Baseline Tests Run (Phase 0)**:
  - `ml-service` `pytest`: **8 / 8 PASSED** (`3.37s`).
  - `aurum` `tsc --noEmit`: **PASSED** (0 errors).
  - `aurum` `vitest`: **17 / 18 test files (60 / 69 tests) PASS** in sandbox (`tests/api.test.ts` requires loopback `127.0.0.1` permission outside sandbox).

---

## 5. Confirmed Discrepancies Between Previous Audit & Current Codebase

1. **Assumed Spread Cost**: Previous audit cited `$0.35` spread (`$0.55/oz` round-trip); actual default in [`ml-service/app/config.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/config.py#L24-L25) is **`$0.30` spread + `2 × $0.10` slippage = `$0.50/oz`** (unless overridden via `.env`).
2. **File Path Locations**: `models.py` and `predictions.py` live under `ml-service/app/api/`, `train.py` under `ml-service/app/`, `sniper_triggers.py` under `ml-service/app/structure/`, and `oandaDemoTrader.ts` under `aurum/server/execution/`.
3. **5 Confirmed Phase 1 Defects Re-Verified in Code**:
   - **Defect 1**: [`models.py:33-55`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py#L33-L55) still requires `registry_cache.get("15min")` and runs unused `15min` inference inside Two-Stage `15min` execution.
   - **Defect 2**: [`oandaDemoTrader.ts:287-291`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts#L287-L291) divides account-currency (`GBP`) risk budget directly by `USD` `slDist` without FX conversion (`~1.27×` oversizing on a GBP account) and omits spread/slippage from the denominator.
   - **Defect 3**: [`models.py:121`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py#L121) hardcodes `in_event_risk_window=False` even though `economic_events` and `ContextService.computeEventRisk` exist in `aurum`.
   - **Defect 4**: [`predictions.py:143-161`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/predictions.py#L143-L161) evaluates the Two-Stage `1H` expansion target against a single `15min` candle close.
   - **Defect 5**: [`backtest.py:194-215`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/backtest.py#L194-L215) enforces an 8-bar (2-hour) time stop, while [`oandaDemoTrader.ts:294-310`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts#L294-L310) places `GTC` orders with no time stop.
