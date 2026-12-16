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
