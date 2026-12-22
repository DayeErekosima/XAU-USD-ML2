# How to Use — BUILD GBPJPY PREDICTOR

A plain-English guide to running, testing, and configuring your **GBP/JPY 1H Carry-Breakout + Selective LightGBM** trading system.

---

## 1. What This System Does (In Plain English)

Every time a **1-hour (`1H`) GBP/JPY candle closes**, the system runs four independent steps in order:

1. **Check the Macro Carry Compass (`D-1` lagged):** Are global yields (`US 10Y`), stocks (`S&P 500`), and fear (`VIX`) pointing **risk-on** (favors `GBP/JPY` up) or **risk-off** (favors `GBP/JPY` down)?
2. **Check the Rule Trigger (`GJ_H1_CARRY_BO`):** Did `GBP/JPY` break above its prior **20-hour high** (or below its prior 20-hour low) with **ADX ≥ 20** in the same direction as the Macro Compass?
3. **Ask the ML Filter (`LightGBM` + Platt Calibration):** Given `17` market & macro features, what is the calibrated probability that this breakout finishes net-profitable after spread and slippage? Only pass trades above the frozen threshold (`Top 50%` or `Top 30%`).
4. **Enforce the Independent Risk Engine:** Even if the ML model loves a trade, the Risk Engine blocks it if daily loss (`1%`), weekly loss (`3%`), max drawdown (`15%`), or the **3-consecutive-loss pause (`24h`)** is active. If approved, it sizes the trade for `0.25%` equity risk (floored down to `0.01` lots).

---

## 2. Folder Map

```text
BUILD GBPJPY PREDICTOR/
├── HOW_TO_USE.md              <-- You are here (step-by-step usage)
├── DESIGN_CHOICES.md          <-- Why every design decision was made
├── README.md                  <-- Quick overview
├── data/                      <-- Local 1H candles + daily macro fundamentals
├── artifacts/                 <-- Saved frozen model (.joblib) & OOS report (.json)
├── notebooks/                 <-- gbpjpy_audit_eda_and_ml.ipynb (visual EDA & ML audit)
├── src/
│   ├── config.py              <-- All settings in one place (strategy, risk, splits)
│   ├── data/loader.py         <-- Loads & cleans UTC data
│   ├── features/              <-- indicators.py, macro.py, pipeline.py (17 features)
│   ├── strategy/              <-- carry_breakout.py (rule signal generator)
│   ├── risk/                  <-- risk_engine.py (sizing + hard safety caps)
│   ├── backtesting/           <-- simulator.py & metrics.py (bid/ask engine)
│   └── models/                <-- trainer.py & evaluate_oos.py (LightGBM + OOS test)
└── tests/test_system.py       <-- Automated anti-leakage & risk-rule tests
```

---

## 3. Running Commands (macOS Terminal)

Open Terminal and navigate to this folder:

```bash
cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/BUILD GBPJPY PREDICTOR"
PY="/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service/.venv/bin/python"
```

### Step A — Run the Safety & Anti-Leakage Tests (Always Run First)
Verifies zero look-ahead bias (future candles and same-day macro data cannot leak), daily/weekly/3-loss risk limits, floored lot sizing, and conservative SL tie-breaking:

```bash
$PY -m pytest tests/test_system.py -v -p no:cacheprovider
```

### Step B — Run the Locked Out-of-Sample Evaluation (`2025–2026`)
Trains the frozen LightGBM + Platt calibrator strictly on **`2016–2024`**, saves `artifacts/gbpjpy_h1_champion.joblib`, evaluates **`2025–2026`** once with full spread stress tests (`1.8p`, `2.5p`, `3.5p`), and saves `artifacts/oos_2025_2026_report.json`:

```bash
$PY -m src.models.evaluate_oos
```

### Step C — Open the Visual EDA & ML Audit Notebook
Install plotting/notebook extras once (`pip install matplotlib jupyter`), then open:
`notebooks/gbpjpy_audit_eda_and_ml.ipynb` in VS Code or Jupyter Lab. It walks step-by-step through data provenance, hourly volatility, macro carry pillars, live zero-lookahead perturbation tests, purged walk-forward training (`2019–2024`), reliability diagrams, feature importance, and pre-2025 equity curves—with `2025–2026` kept locked (`UNLOCK_OOS_2025 = False`).

---

## 4. How to Read the Output Report

Open `artifacts/oos_2025_2026_report.json` after Step B. Check these numbers in order:

1. **`oof_validation.auc` & `platt_coef`:** `auc` should be `> 0.52` and `platt_coef` must be **positive** (proving the model isn't inverted).
2. **`oos_portfolio.lgbm_top50` vs `lgbm_top30` vs `rules_only`:**
   - Look for **higher Win Rate** and **higher Profit Factor (`PF > 1.2`)** on `lgbm_top50`/`lgbm_top30` compared to `rules_only`.
   - Check **`wilson_95_ci`** (the 95% statistical confidence interval around Win Rate) and **`trades`** (more trades = tighter confidence interval).
   - Check **`long` vs `short`** separately so you know the strategy isn't relying on a single one-way market move.
3. **`spread_stress`:** Verify whether the system stays profitable (`PF > 1.0`) even if spreads widen from `1.8p` (IG/Capital.com) to `2.5p` or `3.5p`.

---

## 5. Changing Risk or Broker Settings Safely

All tunable parameters live in one place: `src/config.py`.

- **Switch between % Risk and Fixed Lot Size:**
  - In `RiskConfig`, set `sizing_mode = "pct_risk"` (`risk_pct_per_trade = 0.25`) **or** `sizing_mode = "fixed_lot"` (`fixed_lot = 0.10`).
- **Adjust Broker Spread:**
  - In `StrategyConfig`, set `spread_pips = 1.8` (IG / Capital.com typical) or higher for stress testing.
- **Never disable** `max_daily_loss_pct`, `max_weekly_loss_pct`, `max_drawdown_pct`, or `max_consecutive_losses`.
