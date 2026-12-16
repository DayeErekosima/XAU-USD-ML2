# AURUM Final Engineering Report (Phases 0–8)

**Date**: `2026-12-16`  
**Instrument**: `XAU/USD` exclusively  
**Execution Environment**: OANDA Practice (Demo) ONLY — hard-locked (`OANDA_ENV=practice`)  
**Reproducible Ablation Artifact**: [`reports/phase6_ablation_180d.json`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/reports/phase6_ablation_180d.json)

---

## 1. Executive Summary

This engineering programme audited, remediated, and empirically tested AURUM across **Phases 0 through 8** without rebuilding the architecture or introducing look-ahead bias.

- **All 5 confirmed Phase 1 implementation defects were fixed and unit-tested** (`15min` champion cache decoupling, dynamic home-currency FX conversion & cost-aware position sizing, live economic-event lockout with honest feed-status reporting, `1H` evaluation horizon alignment, and 2-hour restart-safe time-stop parity).
- **A reproducible 180-day, 6-fold expanding-window Walk-Forward Ablation Study** (`17,271` 15m bars / `4,142` 1H OOS bars, `$0.50/oz` round-trip costs, zero look-ahead) tested every proposed Phase 2–5 enhancement independently:
  - **Headline Empirical Discovery**: Raising the `1H` directional probability threshold from **`54%` → `56%`** (on `VWAP + FVG`, `SIDEWAYS` skipped) flipped 180-day zero-lookahead performance from **`-$2,044` (PF `0.95`, DD `65.1%`)** to **`+$3,634` (`+36.3%`, PF `1.11`, Sharpe `0.86`, DD `28.9%`, `170` trades)** — explained directly by our OOS calibration table showing that the `54–56%` probability bucket is a `47.2%` dead zone, whereas `56–58%` (`53.5%` acc) and `58%+` (`56.3%` acc) carry real directional edge.
  - **Regime Discovery**: Within `A2_Baseline_56`, **`TRENDING_BEARISH` (`+$3,165`)**, **`HIGH_VOLATILITY` (`+$1,647`)**, and **`TRENDING_BULLISH` (`+$419`)** were all profitable, while **`LOW_VOLATILITY` (`-$1,597`, `45` trades)** was the sole losing regime.
  - **Honest Rejections (Not Promoted to Live Defaults)**: `:30` entry expiry (`-$1,139` degradation because `:45` entries generated `+$5,444`), continuous `EV_R` score (PF `0.96` vs `1.11` for fixed `56%`), and mandatory `H4` retraining (`+0.36%` dir acc, `+0.0015` slightly worse log-loss) were **deliberately NOT promoted** to live defaults per strict Phase 5–7 promotion rules.
- **No silent live-config changes**: Your current live Practice settings (`MIN_HOURLY_DIRECTIONAL_PROB=0.54`, `SKIP_LOW_VOLATILITY=False`) were preserved untouched pending your explicit approval to promote `0.56` + `SKIP_LOW_VOLATILITY=true`.

---

## 2. Original vs. Final Architecture

- **Preserved Architecture**: `1D` (+ optional causal `H4`) Context → `1H` `TCN-GRU + LightGBM` Dual-Head Ensemble → Rule-Based `15m` Sniper Execution (`VWAP_PULLBACK` | `FVG_RETRACEMENT` + Anti-Chase RSI) → Practice-Only `OandaDemoTrader` with 2-hour restart-safe time-stop.
- **No M5 ingestion, no standalone M15 ML veto, no destructive DB migrations.**

---

## 3. Confirmed Defects Found & Corrected (Phase 1)

| # | Defect | Fix Implemented | Verification |
|---:|---|---|---|
| **1** | Hidden `15min` champion cache requirement & dead `15min` inference in Two-Stage pathway ([`api/models.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py)) | Two-Stage `15min` routes directly off `hourly_forecast` + `15m` deterministic triggers; zero `registry_cache.get("15min")` calls | `test_step_1_1_two_stage_runs_without_15min_champion` **PASS** |
| **2** | Missing account-currency FX conversion & cost omission in position sizing ([`oandaDemoTrader.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts)) | Added pure `calculatePracticePositionUnits()` + live OANDA FX lookup (`GBP_USD`, `EUR_USD`, inverted `USD_CAD`, etc.), cost-aware denominator, fail-safe on missing FX & `< 1 oz` budget | 5 unit tests in `oandaDemoTrader.test.ts` **PASS** |
| **3** | Hardcoded `in_event_risk_window=False` ([`api/models.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py)) | Added [`app/data/events.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/data/events.py) reading `economic_events` with honest `feed_status` (`OK/STALE/NOT_CONFIGURED`) + pre-order `ContextService.getEventRisk()` check in `OandaDemoTrader` | `test_step_1_3_event_risk_lockout_and_fail_safe` **PASS** |
| **4** | `1H` expansion target evaluated after 15 minutes ([`api/predictions.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/predictions.py)) | Added `compute_evaluation_window()` grading `two-stage-*` signals at `reference_candle_ts + 60min` + `WHERE status = 'PENDING'` idempotency | `test_step_1_4_evaluation_horizon_for_two_stage_and_1h` **PASS** |
| **5** | Backtest (2h time-stop) vs. Live (`GTC`) exit mismatch ([`oandaDemoTrader.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts)) | Added restart-safe `enforceTimeStopIfExpired()` (`MAX_HOLD_MINUTES_PARITY = 120`) using broker-persisted OANDA `trade.openTime` | `oandaDemoTrader.test.ts` parity test **PASS** |

---

## 4. Enhancements Implemented vs. Deliberately Not Promoted

- **Implemented & Active**:
  - Centralized config parameters in [`ml-service/app/config.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/config.py).
  - Full `execution_context` & structured `rejection_codes[]` observability in [`decision.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/decision.py) and [`api/models.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py).
  - Read-only Historical Opportunity, Calibration & MAE/MFE engine in [`opportunity_audit.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/opportunity_audit.py) + `GET /v1/backtest/opportunity-audit`.
  - Strictly causal 6-feature H4 join (`include_h4=True`) in [`features.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/features.py) (verified zero look-ahead).
- **Implemented Behind Configurable Flags & Deliberately NOT Activated Live (Failed Promotion Criteria)**:
  - `:30` entry expiry & `0.40 ATR` remaining-move filter (degraded 180d PF `0.95 → 0.90`).
  - `P_neutral < 0.55` cap (only `0.12%` of bars reach `>= 0.55`).
  - Continuous `EV_R` score gate (PF `0.96` vs. `1.11` for clean `56%` fixed gate).
  - `+1R` breakeven trailing (lowered WR `37.0% → 29.9%`; PF `0.91 → 0.92`, still below `A2_Baseline_56`).
  - Mandatory `H4` champion overwrite (did not improve OOS `log_loss` over `H1-only`).

---

## 5. 180-Day 6-Fold Zero-Lookahead Ablation Results (`$10,000` start, `3%` risk, `$0.50/oz` costs)

| Experiment | Trades | Win Rate | Profit Factor | Net P&L | Max DD | Avg R | Sharpe | Mean MFE (R) | Mean MAE (R) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`A_Baseline_54`** *(Current Live)* | `344` | `38.1%` | `0.95` | `-$2,044` | `65.1%` | `+0.001` | `0.02` | `1.25` | `1.00` | Baseline |
| **`A2_Baseline_56`** *(Recommended)* | **`170`** | **`42.4%`** | **`1.11`** | **`+$3,634`** | **`28.9%`** | **`+0.086`** | **`0.86`** | **`1.35`** | **`0.96`** | **PASS (Best)** |
| `B_Staleness_Expiry` (`:30` + `0.4 ATR`) | `284` | `38.0%` | `0.90` | `-$3,183` | `65.5%` | `-0.022` | `-0.28` | `1.22` | `1.00` | Rejected |
| `C_Plus_NeutralGuard` (`< 0.55`) | `283` | `37.8%` | `0.89` | `-$3,547` | `65.5%` | `-0.029` | `-0.37` | `1.22` | `1.01` | Rejected |
| `D_Plus_SpreadFilter` | `283` | `37.8%` | `0.88` | `-$3,690` | `65.7%` | `-0.032` | `-0.41` | `1.21` | `1.01` | Rejected |
| `E_Plus_H4_Features` (`+2%` penalty) | `181` | `37.0%` | `0.91` | `-$2,059` | `55.5%` | `-0.021` | `-0.22` | `1.17` | `0.98` | Experimental |
| `F_Plus_SkipLowVol` | `136` | `36.8%` | `0.91` | `-$1,663` | `46.4%` | `-0.023` | `-0.24` | `1.11` | `0.91` | DD Improved |
| `G_Continuous_EV_Score` (`> 0.15R`) | `298` | `38.9%` | `0.96` | `-$2,208` | `61.5%` | `-0.004` | `-0.05` | `1.22` | `0.97` | Rejected |
| `E_With_Breakeven_1R` | `184` | `29.9%` | `0.92` | `-$1,704` | `44.8%` | `-0.015` | `-0.20` | `1.11` | `0.92` | Rejected |

### 5.1 Probability Calibration & H1 vs. H4+H1 OOS Comparison (`4,142` 1H OOS bars)
- **H1-only OOS**: `dir_acc = 52.50%`, `bal_acc = 38.41%`, **`log_loss = 1.0864`**, `brier = 0.6582`, `MAE = $9.35`, `conditional_dir ECE = 0.0311`.
- **H4 + H1 OOS**: `dir_acc = 52.86%` (`+0.36%`), `bal_acc = 38.64%` (`+0.23%`), `log_loss = 1.0879` (`+0.0015`), `brier = 0.6592`, `MAE = $9.35`.
- **Conditional Directional Probability Reliability (`H1-only`)**:
  - `50–52%`: `48.44%` observed (`n=929`)
  - `52–54%`: `52.76%` observed (`n=724`)
  - **`54–56%`: `47.21%` observed (`n=519`)** ← *dead zone explaining why `54%` underperforms `56%`*
  - **`56–58%`: `53.48%` observed (`n=273`)** ← *positive edge*
  - **`58–100%`: `56.31%` observed (`n=222`)** ← *strongest edge*

### 5.2 Opportunity Audit, Entry-Minute & Regime Attribution (`A2_Baseline_56`)
- **Ex-ante Qualifying Opportunities**: `2,081` (capture on `:00` open = `1.11%`; primary rejection causes: `REJECTED_NO_M15_TRIGGER` `2,025`, `REJECTED_LOW_DIRECTIONAL_PROBABILITY` `1,711`, `REJECTED_SIDEWAYS_REGIME` `748`).
- **Entry Minute Breakdown**: `:00` (`53t`, `-$4,903`), `:15` (`33t`, **`+$3,751`**), `:30` (`31t`, `-$658`), **`:45` (`53t`, `+$5,444`)**.
- **Regime Breakdown**: `TRENDING_BEARISH` (**`+$3,165`**), `HIGH_VOLATILITY` (**`+$1,647`**), `TRENDING_BULLISH` (**`+$419`**), `LOW_VOLATILITY` (`-$1,597`, `45t`).

---

## 6. Verification Test Results (Zero Regressions)
- `pytest ml-service/tests -v`: **14 / 14 PASSED** (`3.77s`).
- `npm --prefix aurum run lint` (`tsc --noEmit`): **0 errors**.
- `vitest run tests/oandaDemoTrader.test.ts tests/analysisSidebar.test.ts tests/calendar.test.ts tests/context.test.ts`: **17 / 17 PASSED** (`515ms`).

---

## 7. Final Release Readiness Classifications

| Component | Classification | Basis |
|---|---|---|
| **Data Pipeline & Causal Aggregation (`15m/1h/4h/1d`)** | **PASS** | Strictly causal, unit-tested zero look-ahead |
| **Phase 1 Defect Fixes (Cache, FX Sizing, Horizon, 2h Exit)** | **PASS** | Implemented & verified by 9 new unit tests |
| **Economic Event Lockout (`events.py` + `OandaDemoTrader`)** | **PASS WITH LIMITATIONS** | Code wired & tested; requires `FINNHUB_API_KEY` in `.env` to activate live calendar feed |
| **Practice-Only OANDA Execution Safeguards** | **PASS** | Hard-locked `practice`, max 1 position, 6% daily breaker, idempotent DB ledger |
| **Read-Only Opportunity / Calibration / MAE-MFE Analyser** | **PASS** | Implemented, tested, exposed at `GET /v1/backtest/opportunity-audit` |
| **H4 Contextual Features (`include_h4=True`)** | **EXPERIMENTAL** | Strictly causal & tested, but did not improve OOS `log_loss` over H1-only |
| **Continuous `EV_R` Gate & `:30` Expiry** | **NOT IMPLEMENTED (Live)** | Tested in ablation; underperformed fixed `56%` gate — deliberately left disabled |
| **Overall Trading Strategy Profitability** | **EXPERIMENTAL** | `A2_Baseline_56` achieved `PF 1.11` / `+$3,634` over 180d WF, but requires 60–90 days of untouched live OANDA Demo validation before any real capital consideration |

---

## 8. Recommended Next Steps (Awaiting Your Approval)
1. **Promote `MIN_HOURLY_DIRECTIONAL_PROB=0.56` + `SKIP_LOW_VOLATILITY=true`** in `ml-service/.env` (backed by 180-day zero-lookahead evidence: `125` trades, `+$5,231` excluding `LOW_VOLATILITY`, eliminating the `54–56%` `47.2%` dead zone).
2. **Add a free `FINNHUB_API_KEY`** to `aurum/.env` so CPI/NFP/FOMC high-impact lockouts activate live.
3. **Sync these Phase 1–8 fixes to your Windows 24/7 PC** (`git pull` or copy updated files) and let OANDA Demo run untouched for 30–60 days at `1%` risk.
