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
- [x] **Step 1.1**: Remove unnecessary `15min` champion dependency & dead inference in Two-Stage pathway (`ml-service/app/api/models.py`)
- [x] **Step 1.2**: Fix GBP/USD (dynamic home-currency) FX conversion & cost-aware sizing in `OandaDemoTrader` (`aurum/server/execution/oandaDemoTrader.ts`) + unit tests
- [x] **Step 1.3**: Wire actual high-impact economic-event lockout (`economic_events` / `ContextService` → `ml-service` & `OandaDemoTrader`) with fail-safe staleness reporting
- [x] **Step 1.4**: Fix prediction horizon storage & evaluation in `ml-service/app/api/predictions.py` (evaluate `1H` targets on `1H` horizon; distinguish `15m` execution signals)
- [x] **Step 1.5**: Align backtest (`backtest.py`) and live practice (`oandaDemoTrader.ts`) exit policy (Option A: 2-hour restart-safe time-stop parity)
- [x] **Step 1.6**: Verify all Phase 1 tests (`pytest` 11/11, `vitest` 6/6, `tsc` 0 errors) & produce Phase 1 remediation summary
- **Phase 1 Status**: **PASS** (Awaiting user approval to begin Phase 2)

---

## Phase 2 — Improve H1 Prediction Quality & M15 Execution Timing
- [x] **Step 2.1**: Audit `P_neutral` distribution (`p50=0.343`, `p90=0.448`, `>=0.55=0.12%`) & conditional directional reliability (`ECE=0.0311`)
- [x] **Step 2.2**: Implement configurable neutral-probability guard (`REJECTED_HIGH_NEUTRAL_PROBABILITY`) & test in 180d ablation (not promoted to default)
- [x] **Step 2.3**: Anchor original `1H` reference price & target; track `distance_travelled_usd`, `remaining_move_usd`, `elapsed_m15_bars`
- [x] **Step 2.4**: Implement configurable intrahour entry expiry (`REJECTED_ENTRY_EXPIRED`) & test in 180d ablation (proved `:45` earned `+$5,444` — not enabled live)
- [x] **Step 2.5**: Implement configurable remaining-move guard (`REJECTED_INSUFFICIENT_REMAINING_MOVE`) & test in 180d ablation
- [x] **Step 2.6**: Implement configurable live spread-to-risk & cost-to-reward filter (`REJECTED_EXCESSIVE_SPREAD`)
- [x] **Step 2.7**: Expose full `execution_context` & `rejection_codes[]` observability in prediction payload
- **Phase 2 Status**: **PASS**

---

## Phase 3 — Introduce Causal H4 Market Context into the H1 Model
- [x] **Step 3.1–3.4**: Implement & zero-lookahead unit-test 6 causal H4 features (`include_h4=True`) in `features.py` with backward `pd.merge_asof`
- [x] **Step 3.5–3.7**: Run 180d Walk-Forward A/B (`H1-only` vs `H4+H1`), H4 disagreement modifier (`+2%`), and `LOW_VOLATILITY` ablation (classified `EXPERIMENTAL` — kept behind flag, no forced champion overwrite)
- **Phase 3 Status**: **PASS**

---

## Phase 4 — Build Read-Only Historical Opportunity, Rejection & MAE/MFE Analyser
- [x] **Step 4.1–4.9**: Built read-only `ml-service/app/ml/opportunity_audit.py` + `GET /v1/backtest/opportunity-audit`, ex-ante opportunity capture, rejection attribution, MAE/MFE, entry-minute latency, and `+1R` breakeven experiment (`reports/phase6_ablation_180d.json`)
- **Phase 4 Status**: **PASS**

---

## Phase 5 — Probability Calibration & Continuous Opportunity Scoring
- [x] **Step 5.1–5.7**: Measured OOS ECE/reliability buckets (uncovered `54–56%` `47.2%` dead zone vs `56%+` edge), benchmarked fixed `54%` vs `56%`, and A/B tested continuous `EV_R` score (PF `0.96` vs `1.11` → retained fixed gate per Step 5.7)
- **Phase 5 Status**: **PASS**

---

## Phase 6 — Unified 180-Day Walk-Forward Validation & Ablation Study
- [x] **Step 6.1–6.8**: Executed reproducible 180-day 6-fold expanding-window Walk-Forward Ablation (`A`, `A2`, `B`, `C`, `D`, `E`, `F`, `G`, `BE_1R`) in `ml-service/scripts/run_phase6_ablation.py` → `reports/phase6_ablation_180d.json`
- **Phase 6 Status**: **PASS**

---

## Phase 7 — Validated Integration & Operational Observability
- [x] **Step 7.1–7.5**: Integrated validated Phase 1 fixes + structured `execution_context` / `rejection_codes[]` + read-only audit endpoint; preserved all Practice-only safeguards; verified `pytest` 14/14, `tsc` 0 errors, `vitest` 17/17
- **Phase 7 Status**: **PASS**

---

## Phase 8 — Final Independent Audit & Release Readiness
- [x] **Step 8.1–8.4**: Completed final regression check & produced `AURUM_FINAL_ENGINEERING_REPORT.md` with honest component readiness classifications
- **Phase 8 Status**: **PASS**
