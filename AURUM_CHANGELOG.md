# AURUM Technical Change Log

All code, configuration, model, and trading-logic changes made during the Engineering Audit, Remediation & Optimisation Programme are recorded here chronologically.

---

## [Phase 0] — 2026-12-16 — Baseline Discovery & Protection (Read-Only)

### Summary
- Completed read-only repository discovery, 19-step pipeline trace, baseline test verification, and discrepancy audit.
- **Application code modified**: None (`0` source files changed).
- **Documentation added**:
  - `AURUM_BASELINE_REPORT.md`
  - `AURUM_IMPROVEMENT_ROADMAP.md`
  - `AURUM_CHANGELOG.md`

### Baseline Verification
- `ml-service` `pytest`: **8 / 8 PASSED** (`3.37s`).
- `aurum` `tsc --noEmit`: **PASSED** (`0` errors).
- Active champions: `1h` (`v20261215_1946`: `LGBM 0.5087` + `TCN-GRU 0.4913`, OOS log-loss `1.0873`, dir acc `51.61%`, MAE `$10.39`) and `1d` (`v20261215_1946`: `LGBM 1.0`, OOS log-loss `1.1026`, dir acc `50.92%`).
- Environment note: Repository is not currently under Git version control; rollback snapshot recommended prior to Phase 1 edits.

### Confirmed Defects Logged for Phase 1
1. Hidden `15min` champion cache requirement in `ml-service/app/api/models.py:33-55`.
2. Missing GBP/USD account-currency conversion & spread cost in `aurum/server/execution/oandaDemoTrader.ts:287-291`.
3. Hardcoded `in_event_risk_window=False` in `ml-service/app/api/models.py:121`.
4. Mismatched `1H` target evaluated on `15min` horizon in `ml-service/app/api/predictions.py:143-161`.
5. Backtest (8-bar / 2h time-stop) vs. Live Practice (`GTC`) exit mismatch (`backtest.py` vs. `oandaDemoTrader.ts`).

---

## [Phase 1] — 2026-12-16 — Confirmed Defect Remediation

### Changes Implemented
1. **Step 1.1 (Removed Hidden `15min` Champion Dependency)**:
   - [`ml-service/app/api/models.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py): `_infer_single_horizon("15min", ...)` now routes directly into Two-Stage execution using `hourly_forecast` + deterministic `15m` triggers without querying `registry_cache.get("15min")` or executing dead `15min` ML inference.
2. **Step 1.2 (Dynamic Home-Currency FX Conversion & Cost-Aware Sizing)**:
   - [`aurum/server/execution/oandaDemoTrader.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts): Added pure `calculatePracticePositionUnits(...)` and live OANDA FX lookup `getUsdPerAccountCurrency(currency)` (`GBP_USD`, `EUR_USD`, inverted `USD_CAD`, etc.), includes `spread + slippage` in risk per oz, fails safely on missing FX rates, and refuses to oversize when even 1 oz exceeds the configured risk budget.
3. **Step 1.3 (Real High-Impact Economic Event Lockout)**:
   - Added [`ml-service/app/data/events.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/data/events.py) (`evaluate_event_risk_from_rows`, `check_event_risk_window`) and config fields `EVENT_RISK_BEFORE_MIN=30`, `EVENT_RISK_AFTER_MIN=15`, `EVENT_RISK_STALE_HOURS=24`, `EVENT_RISK_FAIL_CLOSED=False` in [`ml-service/app/config.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/config.py).
   - Wired live `event_risk_state` into [`ml-service/app/api/models.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/models.py), [`ml-service/app/ml/decision.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/ml/decision.py), and pre-order `ContextService.getEventRisk()` inside [`OandaDemoTrader`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts) (injected via [`aurum/server/index.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/index.ts)).
4. **Step 1.4 (Corrected Two-Stage Evaluation Horizon)**:
   - [`ml-service/app/api/predictions.py`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/ml-service/app/api/predictions.py): Added `compute_evaluation_window(...)` so `two-stage-*` signals are evaluated 1 full hour forward (`reference_candle_ts + 60min`) rather than after 15 minutes, with `WHERE id = :id AND status = 'PENDING'` duplicate-evaluation guard.
5. **Step 1.5 (2-Hour Restart-Safe Time-Stop Parity)**:
   - [`aurum/server/execution/oandaDemoTrader.ts`](file:///Users/daye/Documents/CODE%20WORK/GOLD%20PREDICTOR/aurum/server/execution/oandaDemoTrader.ts): Added `enforceTimeStopIfExpired()` using broker-persisted OANDA `trade.openTime` (`MAX_HOLD_MINUTES_PARITY = 120` matching `backtest.py` `max_hold_bars_15m = 8`), invoked before every new signal check.

### Verification Results
- `pytest ml-service/tests -v`: **11 / 11 PASSED** (`4.24s`), including 3 new tests in `ml-service/tests/test_phase1_fixes.py`.
- `npm --prefix aurum run lint` (`tsc --noEmit`): **0 errors**.
- `vitest run tests/oandaDemoTrader.test.ts`: **6 / 6 PASSED** (`261ms`).

---

## [Phases 2–8] — 2026-12-16 — Execution Timing, Causal H4, Opportunity Audit, 180d Ablation & Final Audit

### Changes Implemented
- **Phase 2**: Centralized execution/timing parameters in `ml-service/app/config.py`; added anchored `1H` target tracking, intrahour staleness/expiry, neutral-prob guard, spread-to-risk filter, `execution_context`, and structured `rejection_codes[]` to `ml-service/app/ml/decision.py` & `ml-service/app/api/models.py`.
- **Phase 3**: Added 6 strictly causal H4 features (`include_h4=True`) via backward `pd.merge_asof` in `ml-service/app/ml/features.py` with zero-lookahead unit test.
- **Phase 4 & 5**: Created read-only `ml-service/app/ml/opportunity_audit.py` (ex-ante opportunity capture, rejection attribution, MAE/MFE, entry-minute breakdown, `+1R` breakeven experiment, OOS ECE calibration) + `GET /v1/backtest/opportunity-audit`.
- **Phase 6**: Created & executed `ml-service/scripts/run_phase6_ablation.py` (180-day 6-fold expanding-window Walk-Forward Ablation) → `reports/phase6_ablation_180d.json`.
  - **Best Validated Configuration**: `A2_Baseline_56` (`170` trades, `42.4%` WR, PF `1.11`, `+$3,634`, DD `28.9%`, Sharpe `0.86`; `+$5,231` excluding `LOW_VOLATILITY`).
  - **Deliberately Not Enabled Live**: `:30` expiry, `EV_R` score gate, `+1R` breakeven, and mandatory `H4` champion overwrite failed promotion criteria.
- **Phase 7 & 8**: Added `ml-service/tests/test_phases_2_3_4.py`, verified full test suites (`pytest` 14/14, `tsc` 0 errors, `vitest` 17/17), and published `AURUM_FINAL_ENGINEERING_REPORT.md`.

---

## [Config Promotion] — 2026-12-16 — Promoted Validated 180d Walk-Forward Winner
- User explicitly approved promoting `MIN_HOURLY_DIRECTIONAL_PROB=0.56` and `SKIP_LOW_VOLATILITY=True` in `ml-service/app/config.py` (backed by 180-day 6-fold zero-lookahead ablation: `A2_Baseline_56` `PF 1.11`, `+$3,634`; `+$5,231` excluding `LOW_VOLATILITY`).
- Updated `ml-service/app/api/models.py`, `ml-service/app/ml/backtest.py`, and `aurum/src/pages/BacktestingPage.tsx` defaults to match `0.56`.
