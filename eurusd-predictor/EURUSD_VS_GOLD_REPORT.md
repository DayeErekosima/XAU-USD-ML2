# EUR/USD vs. Gold (XAU/USD) — Independent Clone & Head-to-Head Backtest Report

> **Independent App Location:** `eurusd-predictor/` (Ports `:8002` ML Service · `:3001` Gateway + Pulsefolio Dark UI · Local Parquet/SQLite storage — 0% impact on Gold's Supabase DB or Gold's `:3000` / `:8001` servers).
>
> **Historical Data Pulled (OANDA Practice):** Full earliest available history from **`2002-05-06` → `2026-12-18` (24.6 years!)**:
> - `1D`: **7,217 bars** (`eurusd_1d.pkl`)
> - `4H`: **36,270 bars** (`eurusd_4h.pkl`)
> - `1H`: **140,179 bars** (`eurusd_1h.pkl`)
> - `15min`: **553,599 bars** (`eurusd_15min.pkl`)

---

## 1. Trained Champion Models (2002–2026, Dec 2026 Held Out OOS)

| Horizon | Model | Training Window | Val Log-Loss | Val MAE (Pips) | Ensemble Weight |
|---|---|---|---:|---:|---:|
| **`1D`** | LightGBM | 2002–2026 (7,217 bars) | `1.0985` | `35.9 pips` | 100% |
| **`4H`** | LightGBM | 2002–2026 (36,270 bars) | `1.0667` | `13.1 pips` | 100% |
| **`1H`** | LightGBM | 2002–2026 (140,179 bars) | `1.0536` | `6.55 pips` | `50.65%` |
| **`1H`** | TCN-GRU | Latest 45,000 H1 bars | `1.0575` | `6.55 pips` | `49.35%` |
| **`1H` Ensemble** | **TCN-GRU + LightGBM** | **OOS 180d Directional Acc: `52.68%`** | **`1.0536`** | **q80: `±9.9 pips`** | — |

---

## 2. Zero-Lookahead Walk-Forward Backtest: `EUR/USD` (1.8 Pip Round-Trip Cost)

### 180-Day Zero-Lookahead (`4,331` H1 bars, 6 expanding folds)
| Configuration | Trades | Win Rate | Profit Factor | Avg R | Net P&L | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| `PROD P1+P2 (07–19 UTC, 56%, Skip SW/LV)` | 214 | 42.1% | **0.74** | `-0.12R` | **`-$3,227`** | 37.8% |
| `PROD P2 ONLY (24h, TC EMA-9)` | 315 | 41.9% | **0.71** | `-0.12R` | **`-$4,608`** | 50.2% |
| `PROD P1+P2 (24h, 56%, Skip SW/LV)` | 333 | 41.1% | **0.65** | `-0.15R` | **`-$5,790`** | 60.5% |
| `DEMO P1+P2 (24h, 53%, Skip SW/LV)` | 342 | 38.6% | **0.55** | `-0.19R` | **`-$7,308`** | 76.1% |
| `DEMO P1+P2 (24h, 53%, Allow SW)` | 488 | 34.8% | **0.43** | `-0.25R` | **`-$9,352`** | 93.8% |
| `PROD P1 ONLY (24h, 56%, Skip SW/LV)` | 20 | 25.0% | **0.16** | `-0.60R` | **`-$2,441`** | 25.6% |

### 30-Day Zero-Lookahead (Most Recent 30 Days)
| Configuration | Trades | Win Rate | Profit Factor | Avg R | Net P&L | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| `PROD P1+P2 (07–19 UTC, 56%, Skip SW/LV)` | 40 | 45.0% | **0.93** | `-0.02R` | **`-$179`** | 10.0% |
| `PROD P2 ONLY (24h, TC EMA-9)` | 60 | 43.3% | **0.86** | `-0.05R` | **`-$530`** | 10.5% |
| `PROD P1+P2 (24h, 56%, Skip SW/LV)` | 63 | 42.9% | **0.79** | `-0.08R` | **`-$877`** | 12.0% |

---

## 3. Head-to-Head Verdict: **GOLD (`XAU/USD`) vs. `EUR/USD`**

Identical `PROD P1+P2 (24h, 56%, Skip SIDEWAYS & LOW_VOLATILITY)` architecture, identical 180-day & 30-day zero-lookahead evaluation:

| Metric | **GOLD (`XAU/USD`)** | **`EUR/USD` (2002–2026)** | Winner |
|---|---:|---:|---|
| **180-Day Trades** | 339 | 333 | — |
| **180-Day Win Rate** | **46.9%** | 41.1% | **GOLD (+5.8%)** |
| **180-Day Profit Factor** | **1.31** | **0.65** | **GOLD (2.0× better)** |
| **180-Day Avg R / Trade** | **`+0.15R`** | **`-0.15R`** | **GOLD** |
| **180-Day Net P&L (`$10k` base)** | **`+$11,670`** | **`-$5,790`** | **GOLD (`+$17,460` swing)** |
| **180-Day Max Drawdown** | **19.1%** | 60.5% | **GOLD (3.2× safer)** |
| **30-Day Win Rate / PF / Net** | **48.1% / `1.40` / `+$1,641`** | 42.9% / `0.79` / `-$877` | **GOLD** |

---

## 4. Why Gold (`XAU/USD`) Decisively Beats `EUR/USD` on This Architecture

1. **Transaction-Cost-to-ATR Ratio (The #1 Killer on `EUR/USD`):**
   - On **Gold (`XAU/USD`)**, 15m ATR is `$8–$12` and OANDA spread+slippage is `$0.50` (**~5% of 1 ATR**).
   - On **`EUR/USD`**, 15m ATR is only **`4–6 pips`** and realistic spread+slippage is **`1.5–1.8 pips`** (**~30–40% of 1 ATR**). Costs eat **6× more** of every trade on `EUR/USD`, turning a `52.68%` directional ML model into negative expectancy after costs.
2. **Trending vs. Mean-Reverting Microstructure:**
   - **Gold** exhibits strong multi-hour directional persistence when `4H` and `15m` align — allowing `1.8R–2.0R` trend-continuation targets (`PF 1.31`).
   - **`EUR/USD`** is the world's most efficient, mean-reverting G10 pair; `15m` trend-continuation pullbacks (`EMA-9` / `VWAP`) get faded aggressively by interbank liquidity providers (`PF 0.65–0.74`).
3. **Recommendation:**
   - **Keep your demo & future live capital on Gold (`XAU/USD`)** — it is overwhelmingly the superior instrument for this `1H ML + 15m Sniper` architecture.
   - Leave `eurusd-predictor` Auto-Execution **OFF** (research/monitoring only). If you ever test a second pair alongside Gold, **`GBP/JPY`** (which has **2–3× higher ATR** and much stronger trend persistence than `EUR/USD`) is a far better structural candidate than `EUR/USD`.
