# AURUM Improvement Roadmap & Verification Checklist

> **Rule**: A task is marked `[x]` **only** when implemented, tested, and verified with recorded results.

## Phase 0 — Environment Discovery, Codebase Mapping & Baseline Protection
- [x] **Step 0.1**: Map complete repository structure (`aurum/`, `ml-service/`, migrations, artifacts, tests)
- [x] **Step 0.2**: Trace 19-step end-to-end execution pipeline & Python ↔ Node.js boundaries
- [x] **Step 0.3**: Record baseline models, config, test results (`pytest` 8/8, `tsc` 0 errors), and prior OOS metrics
- [x] **Step 0.4**: Check Git status (not initialized — rollback plan noted before Phase 1) & dependency versions
- [x] **Step 0.5**: Produce `AURUM_BASELINE_REPORT.md`, `AURUM_IMPROVEMENT_ROADMAP.md`, `AURUM_CHANGELOG.md`
- **Phase 0 Status**: **PASS** (Awaiting user approval to begin Phase 1)

---

## Phase 1 — Correct Confirmed Implementation Defects
- [ ] **Step 1.1**: Remove unnecessary `15min` champion dependency & dead inference in Two-Stage pathway (`ml-service/app/api/models.py`)
- [ ] **Step 1.2**: Fix GBP/USD (dynamic home-currency) FX conversion & cost-aware sizing in `OandaDemoTrader` (`aurum/server/execution/oandaDemoTrader.ts`) + unit tests
- [ ] **Step 1.3**: Wire actual high-impact economic-event lockout (`economic_events` / `ContextService` → `ml-service` & `OandaDemoTrader`) with fail-safe staleness reporting
- [ ] **Step 1.4**: Fix prediction horizon storage & evaluation in `ml-service/app/api/predictions.py` (evaluate `1H` targets on `1H` horizon; distinguish `15m` execution signals)
- [ ] **Step 1.5**: Align backtest (`backtest.py`) and live practice (`oandaDemoTrader.ts`) exit policy (confirm Option A: 2h time-stop vs. Option B: GTC)
- [ ] **Step 1.6**: Verify all Phase 1 tests & produce Phase 1 remediation summary

---

## Phase 2 — Improve H1 Prediction Quality & M15 Execution Timing
- [ ] **Step 2.1**: Audit `P_neutral` distribution, conditional directional probability vs. full 3-class probabilities, and reliability
- [ ] **Step 2.2**: Test & implement configurable neutral-probability guard (`P_neutral < threshold`, e.g. `0.55`) with `REJECTED_HIGH_NEUTRAL_PROBABILITY`
- [ ] **Step 2.3**: Anchor original `1H` reference price & target; track intrahour excursion, remaining distance, and elapsed `M15` bars
- [ ] **Step 2.4**: Implement configurable intrahour entry expiry (e.g., reject late `:45` entries after `:30`)
- [ ] **Step 2.5**: Test & implement configurable remaining-move requirement (`remaining_move >= k * ATR_1h`)
- [ ] **Step 2.6**: Implement live spread-to-risk & transaction-cost-to-reward filter (`REJECTED_EXCESSIVE_SPREAD`)
- [ ] **Step 2.7**: Expose full M15 execution observability fields in prediction payload & logs

---

## Phase 3 — Introduce Causal H4 Market Context into the H1 Model
- [ ] **Step 3.1**: Audit & unit-test `aggregate_candles(df_15m, "4h")` boundary & DST causality
- [ ] **Step 3.2**: Implement 6 causal H4 features (`h4_ema_20_50_diff_atr`, `h4_dist_ema_20_atr`, `h4_rsi_14`, `h4_adx_14`, `h4_pos_range_24`, `h4_regime_sideways`)
- [ ] **Step 3.3**: Implement & test strictly backward `pd.merge_asof` H4 → H1 join (zero forming-bar leakage)
- [ ] **Step 3.4**: Update `build_feature_matrix` schema hash & train/inference parity
- [ ] **Step 3.5**: Retrain `1H` (`TCN-GRU + LightGBM`) with H4 features & run A/B walk-forward comparison vs. H1-only
- [ ] **Step 3.6**: Evaluate H4/H1 disagreement as a contextual priority/threshold modifier
- [ ] **Step 3.7**: Independently evaluate `LOW_VOLATILITY` regime handling

---

## Phase 4 — Build Read-Only Historical Opportunity, Rejection & MAE/MFE Analyser
- [ ] **Step 4.1–4.2**: Create read-only `ml-service/app/ml/opportunity_audit.py` + API endpoint
- [ ] **Step 4.3–4.5**: Define ex-ante qualifying moves (`1.8 × ATR_15m` before `1.0 × ATR_15m`), attribute Categories A–H, compute capture rates
- [ ] **Step 4.6–4.8**: Compute trade MAE/MFE (USD, ATR, R), entry latency cost (`:00/:15/:30/:45`), and `+1R` breakeven trailing experiment
- [ ] **Step 4.9**: Generate reproducible Opportunity Analysis Report (JSON + CSV)

---

## Phase 5 — Probability Calibration & Continuous Opportunity Scoring
- [ ] **Step 5.1**: Measure OOS ECE, Brier, log-loss, and reliability curves across classes, regimes, and sessions
- [ ] **Step 5.2**: Benchmark fixed probability thresholds (`54%–58%`) on identical walk-forward folds
- [ ] **Step 5.3–5.6**: Design, calibrate, and A/B test continuous $\text{EV}_R$ opportunity score vs. fixed gate (retaining fixed gate unless robustly superior)

---

## Phase 6 — Unified 180-Day Walk-Forward Validation & Ablation Study
- [ ] **Step 6.1–6.3**: Lock reproducible 6-fold 180-day walk-forward benchmark with identical costs & exit parity
- [ ] **Step 6.4**: Run controlled ablation study (Baseline → A → B → C → D → E → F → G)
- [ ] **Step 6.5–6.7**: Control selection bias, apply promotion criteria, evaluate final untouched holdout once

---

## Phase 7 — Validated Integration & Operational Observability
- [ ] **Step 7.1–7.4**: Integrate only validated changes, standardize structured rejection reasons, preserve all Practice-only safeguards
- [ ] **Step 7.5**: Execute full 20-scenario end-to-end integration test suite (mocked / Practice only)

---

## Phase 8 — Final Independent Audit & Release Readiness
- [ ] **Step 8.1–8.2**: Re-audit full system & verify zero regressions against Phase 0 baseline
- [ ] **Step 8.3–8.4**: Produce `AURUM_FINAL_ENGINEERING_REPORT.md` with honest component classifications (`PASS` / `PASS WITH LIMITATIONS` / `EXPERIMENTAL` / `NOT IMPLEMENTED` / `FAILED`)
