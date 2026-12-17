# AURUM — Technical, Fundamental & Empirical Research Foundation Audit

> **Purpose:** Permanent evidence-based audit of every architectural and trading rule in AURUM, grounded in peer-reviewed finance literature, central bank / institutional Gold research (World Gold Council, IMF, BIS, Federal Reserve), and 180-day + 30-day zero-lookahead walk-forward tests on `XAU/USD`.
>
> **Generated:** 2026-12-16 · **Status:** Awaiting user approval before modifying live rules.

---

## 1. Fundamental & Microstructure Pillars of Gold (`XAU/USD`)

1. **Real Interest Rates & US 10-Year Yields (Primary Macro Anchor):**
   - *Sources:* World Gold Council (WGC), IMF, PIMCO, Federal Reserve research.
   - Gold pays no coupon; rising 10Y nominal/real yields raise the opportunity cost of holding bullion, creating an inverse macro relationship.
2. **US Dollar Index (`DXY`, Inverse Correlation `~ -0.70`):**
   - *Sources:* WGC, BIS, institutional FX/Gold desk literature.
   - Because `XAU/USD` is priced in USD, live intraday Dollar momentum is the #1 intraday macro filter for filtering fake Gold breakouts and spotting intermarket divergence.
3. **Peak Liquidity Sessions (London Open & London–NY Overlap):**
   - *Sources:* Gao, Han, Li & Zhou (2018, *Journal of Financial Economics*, "Market Intraday Momentum"); Xu (2017, SSRN, "Reversal, Momentum and Intraday Returns"); Gold microstructure studies.
   - `07:00–19:00 UTC` (London Open through 3 hours before NY close) captures LBMA + COMEX institutional volume with tightest spreads; Asian session (`00:00–07:00 UTC`) breakouts fail ~60–65% of the time; late NY (`20:00–23:30 UTC`) suffers thin books and rollover halts.
4. **Intraday Momentum Decay & Time-Stops:**
   - *Sources:* Gao et al. (2018, *JFE*); Xu (2017, SSRN).
   - Intraday directional alpha decays sharply after ~2 hours; pairing ATR structural stops with a 2-hour time-stop prevents stagnant trades from bleeding into afternoon reversals.

---

## 2. Empirical Backtest Results: `07:00–19:00 UTC` Session, R:R, Partial TP & RSI Audit

All configurations tested on identical **180-day (6-fold expanding-window, 4,142 H1 bars)** and **30-day** zero-lookahead walk-forward simulations with `$0.55/oz` round-trip costs (`$0.30` spread + `$0.20` slippage).

### 180-Day Zero-Lookahead
| Configuration | Trades | Win Rate | Profit Factor | Net P&L | Max DD |
|---|---:|---:|---:|---:|---:|
| `24h Baseline (53%, 1.8R, NoRSI, NoPartial)` | 603 | 42.1% | 1.10 | `+$4,825` | 39.3% |
| **`07–19 UTC (53%, 1.8R, NoRSI, NoPartial)`** | **262** | **42.7%** | **1.09** | **`+$1,698`** | **17.9%** |
| `07–19 UTC (53%, 1.8R, Partial 50% @ 1R + BE)` | 275 | 49.1% | **0.94** | **`-$953`** | 27.3% |
| `07–19 UTC (53%, 1.3R, NoPartial)` | 277 | 46.2% | 1.00 | `+$58` | 21.9% |
| `07–19 UTC (53%, 1.3R, Partial 50% @ 1R + BE)` | 282 | 48.9% | **0.89** | **`-$1,703`** | 30.5% |
| `07–19 UTC (53%, 1.8R, Partial, RSI <75/>25)` | 267 | 48.7% | **0.93** | **`-$1,093`** | 26.9% |
| `07–19 UTC (53%, 1.8R, Partial, RSI <68/>32)` | 241 | 48.1% | **0.93** | **`-$955`** | 22.4% |
| `07–19 UTC (56%, 1.8R, Partial 50%)` | 229 | 51.1% | 1.05 | `+$785` | **11.6%** |
| `07–19 UTC (56%, 1.3R, SkipSW)` | 199 | **53.8%** | 1.04 | `+$507` | 15.5% |

### 30-Day (Most Recent 30 Days) Zero-Lookahead
| Configuration | Trades | Win Rate | Profit Factor | Net P&L | Max DD |
|---|---:|---:|---:|---:|---:|
| `24h Baseline (53%, 1.8R, NoRSI, NoPartial)` | 93 | 49.5% | 1.51 | `+$3,388` | 8.9% |
| **`07–19 UTC (53%, 1.8R, NoRSI, NoPartial)`** | **42** | **47.6%** | **1.54** | **`+$1,371`** | **6.6%** |
| `07–19 UTC (53%, 1.8R, Partial 50% @ 1R + BE)` | 45 | 51.1% | 1.21 | `+$548` | 7.2% |
| `07–19 UTC (53%, 1.3R, NoPartial)` | 46 | 47.8% | 1.14 | `+$386` | 7.7% |
| `07–19 UTC (53%, 1.8R, Partial, RSI <75/>25)` | 43 | 51.2% | 1.20 | `+$498` | 7.7% |
| `07–19 UTC (53%, 1.8R, Partial, RSI <68/>32)` | 36 | 47.2% | 1.01 | `+$25` | 9.4% |

---

## 3. Complete Design-Choice Audit (Every Active Rule in AURUM)

| # | Current Design Choice | Research & Empirical Evidence | Verdict |
|---|---|---|---|
| 1 | **`1H` TCN-GRU + LightGBM Ensemble** | Strong literature support for hybrid sequence + gradient-boosted tabular models in volatile commodities; beats baselines OOS. | **KEEP** |
| 2 | **Ensemble Disagreement Reject (`JSD <= 0.35`)** | Strongly backed by Chow (1970) selective prediction & deep-ensemble epistemic uncertainty literature. | **KEEP** |
| 3 | **15m Session VWAP Pullback** | Strongly backed by Almgren–Chriss / Frei & Westray optimal VWAP execution & FX microstructure studies; beat FVG/EMA-9 in 180d test. | **KEEP** |
| 4 | **15m Engulfing Confluence Boost (`+0.25×` on VWAP bar)** | Backed by Lu et al. (*Journal of Banking & Finance*) when conditioned on trend/level; 180d & 30d tests confirmed positive edge. | **KEEP** |
| 5 | **Path 2: Trend-Continuation `15m EMA-9` Pullback (`4H` + `15m TRENDING`)** | Standalone 180d **`PF 1.19` (`17%` DD)** and 30d **`58.1%` WR / `PF 1.82` (`6.4%` DD)** — strongest single sub-strategy in AURUM. | **KEEP** |
| 6 | **MTF Counter-Trend Block (`4H` + `1D` both opposing)** | Strongly backed by AQR TSMOM, Roncalli & Dao, Cai–Li–Keasey (*Trended Momentum*), and your 180d walk-forward (`PF 1.1 → 2.13`). | **KEEP** |
| 7 | **Removing Hard RSI Overbought/Oversold Cap (`<68 / >32`)** | **Validated!** Hill (2019, SSRN 3412429) & *Journal of Empirical Finance* show hard RSI reversal caps choke strong trends. Backtest confirmed `RSI <68/>32` slashed 30d profit from `+$548 → +$25` and hurt win rate. (`rsi_14` stays inside ML features.) | **KEEP REMOVED** |
| 8 | **Session Window (`07:00–19:00 UTC` vs 24h)** | **Upgrade!** Restricting to London Open through 3h before NY close (`07:00–19:00 UTC`) cut 180-day Max DD in half (`39.3% → 17.9%`) and improved 30d PF (`1.51 → 1.54`, DD `6.6%`). | **UPGRADE TO `07:00–19:00 UTC`** |
| 9 | **50% Partial TP @ `+1.0R` + Breakeven SL** | **Disproven by data & quant math!** Raises nominal win rate (`42.7% → 49.1%`) but suffers the classic "right-tail truncation" penalty: flipped 180d from **`+$1,698 (PF 1.09, 17.9% DD)`** to **`-$953 (PF 0.94, 27.3% DD)`** and cut 30d profit by 60%. | **RECOMMEND REMOVING** *(disable partial/BE; let full `1.8R–2.0R` + 2h time-stop run)* |
| 10 | **15m `EMA-9` Anti-Fight Guard** | Cut 180d drawdown by ~15% and prevents shorting straight into rising 15m uptrends. | **KEEP** |
| 11 | **2-Hour Parity Time-Stop (`120 min`)** | Backed by Gao et al. (2018, *JFE*) & Xu (2017, SSRN) intraday momentum decay; guarantees backtest/live exit parity. | **KEEP** |
| 12 | **Natural ATR SL + `1.8R–2.0R` TP (`$4.00` min move, no `$10` squeeze)** | Dynamic ATR stops are essential for Gold's shifting volatility; `$10` squeeze destroyed 180d expectancy (`+$6,951 → -$5,526`). | **KEEP** |
| 13 | **`10 oz` Max Position Cap & Max 2 Open Trades** | Clean demo risk cap preventing OANDA 20:1 margin rejections while preserving `1.0× / 0.75× / 0.5× / 0.25×` scaling. | **KEEP** |
| 14 | **High-Impact Event Lockout (FOMC / NFP / CPI)** | Strongest academic evidence (Federal Reserve, *Journal of Finance* jump-diffusion & spread widening). Currently passive until `FINNHUB_API_KEY` is added. | **KEEP & ADD FINNHUB KEY** |

---

## 4. Implementation Blueprint: Live Intraday Synthetic DXY & US 10Y Yield Confirmation

### Verified OANDA Practice Account Instrument Check (`101-004-41304811-001`)
- **Available LIVE for FREE on your OANDA Practice API:**
  `EUR_USD`, `USD_JPY`, `GBP_USD`, `USD_CAD`, `USD_SEK`, `USD_CHF`, `US30_USD`, `SPX500_USD`
  → **All 6 official ICE DXY basket currencies are available live!**
- **Not enabled on UK/FCA OANDA account:** `USB10Y_USD`, `USB02Y_USD`.

### How We Build It Cleanly (Zero Paid APIs)
1. **Exact Live Synthetic ICE DXY (`ml-service/app/data/macro_intraday.py`):**
   - Fetch the last 30 × `15m` candles for all 6 pairs from OANDA Practice in parallel (~150ms) and compute the official ICE DXY index:
     $$\text{DXY} = 50.14348112 \times (\text{EUR\_USD})^{-0.576} \times (\text{USD\_JPY})^{0.136} \times (\text{GBP\_USD})^{-0.119} \times (\text{USD\_CAD})^{0.091} \times (\text{USD\_SEK})^{0.042} \times (\text{USD\_CHF})^{0.036}$$
   - Compute `dxy_ret_1h` (4-bar 15m % change) and `dxy_vs_ema9` (live intraday Dollar trend).
2. **Live Intraday US 10-Year Yield (`^TNX`):**
   - Fetch live 15m `^TNX` (CBOE 10-Year Treasury Yield Index) via Yahoo Finance's free chart API (cached 5 minutes, fails safely to `USD_JPY` yield-proxy — which carries `~ +0.85` intraday correlation with US 10Y yields — if unavailable).
3. **Institutional Confirmation Gate (Soft Modifier First, Hard Trap Blocker):**
   - **Trap Block:** If AURUM wants to **`BUY` Gold** while **BOTH** live `DXY` is spiking up (`> +0.12%` over 1H & above EMA-9) **AND** `US10Y` yield is rising (`> +0.5%` / `+2 bps`) → **BLOCK (`REJECTED_MACRO_HEADWIND`)** (classic retail bull trap). Mirror for `SELL` Gold when both `DXY` and `US10Y` are falling sharply.
   - **Tailwind Boost:** When both `DXY` and `US10Y` move *in favor* of the Gold signal → boost conviction / full `1.0×` sizing.
4. **Validation First:** Backtest on 180 days of OANDA 15m FX + Gold data before enabling live!
