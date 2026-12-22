# How to Use — NEXT_CANDLE_AI (Decision-Support Forecasting Engine)

A plain-English guide to autofilling your high-dimensional time-series dataset, training the **~5.3M-parameter Temporal Transformer** on Google Colab GPU, and reviewing next-candle forecasts before deciding whether to trade manually.

---

## 1. What This System Produces

Instead of auto-trading, this system generates a **human-review forecast table** for every completed candle (`4h` or `15m`):

| Timestamp (UTC) | Price Now | **Predicted Next Close** | Expected Move | Predicted Range (Low – High) | P(Up) | Model Confidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2026-12-18 16:00` | `3650.00` | **`3655.40`** | `+$5.40` | `3646.20 – 3661.80` | `68.4%` | `HIGH` |

- **Exact 1-row shifted target:** Row `t` uses only features known at bar `t` close (`price_now`) to predict bar `t+1` (`target_next_close`).
- **Why we train on log-returns (`log(close[t+1] / close[t])`):** Neural networks fail when raw prices reach all-time highs (e.g., Gold at `$3,650+`). Predicting 1-step log-return and reconstructing `price_now * exp(pred_log_ret)` keeps the model accurate at any price level.

---

## 2. Step 1 — Autofill Your Dataset Locally (One Command)

Run from `NEXT_CANDLE_AI/` whenever you want fresh candles + global macro data (`US 10Y`, `US 2Y`, `VIX`, `DXY`, `S&P 500`, `Brent`, `HYG`):

```bash
cd "/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI"
PY="/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service/.venv/bin/python"

# Gold (XAU/USD) — builds both 4H and 15m (~80 causal features each)
$PY -m src.autofill_all XAU_USD 4h 15m

# Or switch to GBP/JPY or EUR/USD anytime:
$PY -m src.autofill_all GBP_JPY 4h 15m
$PY -m src.autofill_all EUR_USD 4h 15m
```

This creates portable compressed files in `data/datasets/`:
- `xauusd_4h_dataset.csv.gz` & `xauusd_4h_dataset_schema.json`
- `xauusd_15m_dataset.csv.gz` & `xauusd_15m_dataset_schema.json`

---

## 3. Step 2 — Train the ~5.3M-Parameter Model on Google Colab GPU

1. Open **[Google Colab](https://colab.research.google.com/)** and upload `notebooks/Colab_NextCandle_Transformer_5M.ipynb`.
2. Go to **Runtime → Change runtime type → GPU** (Free **T4** or Pro **L4 / A100** — the notebook auto-detects your GPU and picks optimal batch size + `bf16`/`fp16` mixed precision).
3. Upload `data/datasets/xauusd_4h_dataset.csv.gz` (or mount Google Drive and point `DATASET_PATH` to it).
4. Click **Runtime → Run all**.

### What the Colab Notebook Automatically Checks
- **Strict Chronological Split:** Train (`70%`) → Validation (`15%`, early stopping & LR scheduler) → Unseen Test (`15%`). Scaler (`RobustScaler`) is fitted **strictly on Train only**.
- **Naive Persistence Baseline Check:** Compares the 5.3M-parameter Transformer directly against *"predict no change (`pred = price_now`)"* on MAE, RMSE, and Directional Accuracy—so you can see immediately whether the neural network is genuinely beating random walk.
- **Human-Review Signal Table & Plots:** Displays the latest predicted next-candle prices, expected high/low bands, `P(Up)`, and model confidence scores, and saves `next_candle_transformer_best.pt` to download.

---

## 4. Verify Anti-Leakage Tests Locally

```bash
$PY -m pytest tests/test_dataset_and_model.py -v -p no:cacheprovider
```
