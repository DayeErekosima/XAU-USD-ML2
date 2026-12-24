# Saved Future Upgrade: Option B — AURUM `Prob-Highest` Guard

- **Status**: Saved for later (Live AURUM `ml-service/app/ml/decision.py` left untouched for now).
- **Rule**: Keep all existing AURUM `PROD P1+P2` gates (`cond >= 56%`, `skip_sideways=True`, `skip_low_volatility=True`, `15m` VWAP/FVG sniper, `50%` Partial TP @ `+1.0R` + Breakeven SL) **AND** add a single guard: **never authorize a trade when `P(Flat) >= max(P(Up), P(Down))`**.
- **Verified 9-Month 2026 Walk-Forward OOS (`2026-03-31 -> 2026-12-22`, 3% risk/trade)**:
  - Existing AURUM (`PROD P1+P2`): `69` trades | `PF 1.10` | `Max DD 14.10%`
  - **Option B (Combined + `Prob-Highest` Guard)**: **`55` trades | `PF 1.18` | `Max DD 14.68%`** (cut 14 losing flat-chop trades)
  - Pure `Prob-Highest` (without `56%` gate): `283` trades | `PF 0.80` | `Max DD 69.44%` (rejected — do not use standalone)
- **Implementation location when requested**: `ml-service/app/ml/decision.py` around lines 358–363 (`bias_passed = (dir_prob_cond >= eff_min_prob) and (max(p_up, p_down) > p_neutral)`).
