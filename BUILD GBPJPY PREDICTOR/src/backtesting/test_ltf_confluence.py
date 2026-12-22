"""Tests GBP/JPY 15m, 5m, and 1m entries gated by strictly causal Hourly/4H/Daily (+ Carry Macro) Confluence.
Evaluates on 2023-2024 (Val) and 2025 (OOS). 2026 remains strictly locked!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting.simulator import run_portfolio_backtest
from src.config import DATA_DIR, PROJECT_ROOT, RiskConfig, StrategyConfig
from src.data.loader import load_daily_fundamentals, load_h1_candles
from src.features.indicators import adx, atr, ema
from src.features.pipeline import build_feature_dataframe


def build_htf_context() -> pd.DataFrame:
    """Strictly completed 1H + 4H + 1D + D-1 Carry Macro table indexed by h1_avail = h1_open + 1h."""
    cutoff = pd.Timestamp("2026-01-01", tz="UTC")
    h1 = load_h1_candles()
    h4 = pd.read_pickle(PROJECT_ROOT.parent / "gbpjpy-predictor" / "data" / "gbpjpy_4h.pkl")
    d1 = pd.read_pickle(PROJECT_ROOT.parent / "gbpjpy-predictor" / "data" / "gbpjpy_1d.pkl")
    fund = load_daily_fundamentals()
    for d in (h4, d1):
        d.index = d.index.tz_localize("UTC") if d.index.tz is None else d.index.tz_convert("UTC")

    h1 = h1[(h1.index >= "2022-06-01") & (h1.index < cutoff)].copy()
    h4 = h4[(h4.index >= "2022-06-01") & (h4.index < cutoff) & (h4["high"] > h4["low"])].sort_index().copy()
    d1 = d1[(d1.index >= "2021-01-01") & (d1.index < cutoff) & (d1["high"] > d1["low"])].sort_index().copy()
    fund = fund[fund.index < cutoff].copy()

    df1 = build_feature_dataframe(h1, fund, 20)

    h4_e20, h4_e50 = ema(h4["close"], 20), ema(h4["close"], 50)
    h4_ctx = pd.DataFrame({
        "h4_avail": h4.index + pd.Timedelta(hours=4),
        "h4_bias": np.where((h4["close"] > h4_e50) & (h4_e20 > h4_e50), 1,
                   np.where((h4["close"] < h4_e50) & (h4_e20 < h4_e50), -1, 0)).astype(np.int8),
        "h4_adx": adx(h4["high"], h4["low"], h4["close"], 14).values,
    }).sort_values("h4_avail")

    d1_e20, d1_e50 = ema(d1["close"], 20), ema(d1["close"], 50)
    d1_ctx = pd.DataFrame({
        "d1_avail": d1.index + pd.Timedelta(hours=24),
        "d1_bias": np.where((d1["close"] > d1_e50) & (d1_e20 > d1_e50), 1,
                   np.where((d1["close"] < d1_e50) & (d1_e20 < d1_e50), -1, 0)).astype(np.int8),
    }).sort_values("d1_avail")

    left = pd.DataFrame({"_t": df1.index, "dec_t": df1.index + pd.Timedelta(hours=1)})
    m4 = pd.merge_asof(left, h4_ctx, left_on="dec_t", right_on="h4_avail", direction="backward").set_index("_t")
    m1 = pd.merge_asof(left, d1_ctx, left_on="dec_t", right_on="d1_avail", direction="backward").set_index("_t")

    c, e20, e50 = df1["close"].values, df1["ema20"].values, df1["ema50"].values
    b1 = np.where((c > e50) & (e20 > e50), 1, np.where((c < e50) & (e20 < e50), -1, 0)).astype(np.int8)
    b4 = m4["h4_bias"].fillna(0).astype(np.int8).values
    bd = m1["d1_bias"].fillna(0).astype(np.int8).values
    cb = df1["carry_bias"].values
    vol_ok = (df1["adx14"].values >= 20) & (m4["h4_adx"].values >= 18) & (df1["atr_ratio"].values >= 0.85)

    g1 = np.where((b1 == 1) & (b4 == 1) & (bd == 1) & vol_ok, 1,
         np.where((b1 == -1) & (b4 == -1) & (bd == -1) & vol_ok, -1, 0)).astype(np.int8)
    g5 = np.where((g1 == 1) & (cb == 1), 1, np.where((g1 == -1) & (cb == -1), -1, 0)).astype(np.int8)

    return pd.DataFrame({
        "htf_avail": df1.index + pd.Timedelta(hours=1),
        "g1_bias": g1,
        "g5_bias": g5,
    }).sort_values("htf_avail")


def eval_ltf(tf_label: str, filename: str, tf_min: int, max_hold_bars: int, htf: pd.DataFrame, val_start: str):
    path = DATA_DIR / filename
    df = pd.read_pickle(path)
    df = df[df["high"] > df["low"]].sort_index().copy()

    # Strictly causal merge: LTF bar opened at t closes at t + tf_min -> sees HTF with htf_avail <= t + tf_min
    left = pd.DataFrame({"_t": df.index, "dec_t": df.index + pd.Timedelta(minutes=tf_min)})
    mg = pd.merge_asof(left, htf, left_on="dec_t", right_on="htf_avail", direction="backward").set_index("_t")
    stale = (mg["dec_t"] - mg["htf_avail"]) > pd.Timedelta(hours=3)
    mg.loc[stale | mg["htf_avail"].isna(), ["g1_bias", "g5_bias"]] = 0
    df["g1_bias"] = mg["g1_bias"].fillna(0).astype(np.int8).values
    df["g5_bias"] = mg["g5_bias"].fillna(0).astype(np.int8).values

    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    df["ema20"] = ema(c, 20)
    df["atr14"] = atr(h, l, c, 14)
    df["hh20"] = h.rolling(20).max().shift(1)
    df["ll20"] = l.rolling(20).min().shift(1)

    ov, hv, lv, cv = o.values, h.values, l.values, c.values
    e20, hh, ll = df["ema20"].values, df["hh20"].values, df["ll20"].values
    g1, g5 = df["g1_bias"].values, df["g5_bias"].values
    hr = df.index.hour
    no_roll = ~((hr >= 21) & (hr < 23))

    scfg = StrategyConfig(sl_atr=3.0, tp_atr=2.1, max_hold_bars=max_hold_bars, spread_pips=1.8, slippage_pips=0.2)
    rcfg = RiskConfig(min_sl_pips=6.0 if tf_min <= 5 else 10.0)

    print(f"\n================ {tf_label} ENTRIES GATED BY 1H+4H+1D CONFLUENCE (IG/Capital 1.8p+0.2p) ================")
    for name, sig in [
        ("G1 (1H+4H+1D) + LTF BO20",          np.where(no_roll & (g1 == 1) & (cv > hh), 1, np.where(no_roll & (g1 == -1) & (cv < ll), -1, 0)).astype(np.int8)),
        ("G5 (1H+4H+1D+Carry) + LTF BO20",    np.where(no_roll & (g5 == 1) & (cv > hh), 1, np.where(no_roll & (g5 == -1) & (cv < ll), -1, 0)).astype(np.int8)),
        ("G1 (1H+4H+1D) + LTF EMA20 PB",      np.where(no_roll & (g1 == 1) & (lv <= e20) & (cv > e20) & (cv > ov), 1, np.where(no_roll & (g1 == -1) & (hv >= e20) & (cv < e20) & (cv < ov), -1, 0)).astype(np.int8)),
        ("G5 (1H+4H+1D+Carry) + LTF EMA20 PB",np.where(no_roll & (g5 == 1) & (lv <= e20) & (cv > e20) & (cv > ov), 1, np.where(no_roll & (g5 == -1) & (hv >= e20) & (cv < e20) & (cv < ov), -1, 0)).astype(np.int8)),
    ]:
        print(f"  {name}")
        for lbl, s0, s1 in [(f"VAL ({val_start[:7]}->24)", val_start, "2025-01-01"), ("OOS (2025)        ", "2025-01-01", "2026-01-01")]:
            t0, t1 = pd.Timestamp(s0, tz="UTC"), pd.Timestamp(s1, tz="UTC")
            w = max(0, df.index.searchsorted(t0) - 220)
            e = df.index.searchsorted(t1)
            sub = df.iloc[w:e]
            s_sub = np.where((sub.index >= t0) & (sub.index < t1), sig[w:e], 0).astype(np.int8)
            m = run_portfolio_backtest(sub, s_sub, scfg, rcfg)["metrics"]
            print(f"    {lbl}: n={m['trades']:3d} ({m['tpm']:4.1f}/mo) | WR={m['win_rate']:5.1f}% | PF={m['pf']:5.2f} | Ret={m['return_pct']:+6.2f}% | DD={m['max_dd_pct']:4.2f}% | Sharpe={m['sharpe']:+5.2f}")


if __name__ == "__main__":
    htf = build_htf_context()
    eval_ltf("15-MINUTE (M15)", "gbpjpy_15m.pkl", 15, 48, htf, "2023-02-01")
    eval_ltf("5-MINUTE  (M5)",  "gbpjpy_5m.pkl",   5, 48, htf, "2023-02-01")
    eval_ltf("1-MINUTE  (M1)",  "gbpjpy_1m.pkl",   1, 45, htf, "2024-07-01")
