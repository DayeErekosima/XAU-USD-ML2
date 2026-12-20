# EUR/USD Hybrid Intraday Bot

Independent research + trading app (separate from AURUM Gold, `eurusd-predictor` macro swing, and `gbpjpy-predictor`).

Architecture: **Python data → features → ML probability → rule/regime filter → risk engine → execution (OANDA API)**.
The ML model never bypasses the risk engine.

- Main line: **M5 intraday** (holds minutes–hours), context from M15/H1.
- Research line: **M1 scalping**, tested separately on real tick bid/ask.

## Roadmap
| Phase | Scope | Done when |
|---|---|---|
| **1. Data** ✅ in progress | OANDA bid/ask M1/M5/M15/H1 (2016→), Dukascopy ticks, cleaning, quality report | Integrity tests pass, M1→higher-TF rebuild matches, OANDA vs Dukascopy agree within broker-feed differences |
| 2. Rule baseline | Regime detection (ATR/ADX/EMA/BB width), entry/exit, spread filter, sizing | Every trade explainable; backtested on 2016–2022, selected on 2023–2024 |
| 3. ML | Cost-aware triple-barrier labels, LogReg → XGBoost/LightGBM, calibration | Beats rule baseline out-of-sample after costs |
| 4. Hybrid | ML + regime filter + risk engine | Measurable improvement, not just more trades |
| 5. Execution | OANDA live/demo executor, stale-signal protection, kill switches | Never trades on stale/invalid predictions |
| 6. Robustness | Locked 2025–2026 OOS, spread/slippage/latency sensitivity | Robust under worse costs |
| 7. Demo | Continuous demo run with full decision logs | Live matches tested behaviour |

## Data splits (fixed up front)
Train `2016–2022` · Validation `2023–2024` · Locked test `2025-01-01 → latest`.

## Phase 1 commands (from this folder)
```bash
PY="../ml-service/.venv/bin/python"
$PY -m src.pipeline download              # OANDA bid/ask candles (network)
$PY -m src.pipeline ticks 2026-09 2026-11 # Dukascopy ticks (network)
$PY -m src.pipeline process               # clean + quality report -> reports/phase1_data_quality.json
$PY -m pytest tests -q
```

Layout: `data/raw` (untouched downloads) · `data/processed` (cleaned) · `data/ticks` · `src/data` · `tests` · `reports`.
