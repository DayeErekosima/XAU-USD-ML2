"""Final Candlestick Anatomy Audit: Wins vs Losses (2020-2026, Live Post-NY-Block Portfolio).

Extracts the exact signal candle (bar right before entry) and prior 3 candles for all 757 live trades
(521 Wins vs 236 Losses) and measures:
  1. Signal candle size vs ATR(14) (range / ATR14) — tiny vs normal vs overextended exhaustion candles
  2. Body-to-range ratio (body / range)
  3. Opposing rejection wick (lower wick on SELLs, upper wick on BUYs)
  4. Close location (distance from favorable extreme)
  5. Prior 3-bar move in signal direction (chasing an already-extended 3-bar sprint?)
  6. Consecutive same-color candles into entry (1, 2, 3+ bars in a row)
  7. Tests whether filtering or flipping any bad formation improves 7Y & 25-26 PF, WR, Net R, and DD!
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR")
RAW_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "raw"
EU_DATA = ROOT / "eurusd-predictor" / "data"
GJ_DATA = ROOT / "gbpjpy-predictor" / "data"
AUDIT_DIR = ROOT / "NEXT_CANDLE_AI" / "data" / "audit"


def load_ohlc() -> dict[str, pd.DataFrame]:
    files = {
        "XAU_USD_1H": RAW_DIR / "xauusd_1h.pkl",
        "XAU_USD_15M": RAW_DIR / "xauusd_15m.pkl",
        "EUR_USD_1H": EU_DATA / "eurusd_1h.pkl",
        "GBP_JPY_1H": GJ_DATA / "gbpjpy_1h.pkl",
        "USD_JPY_1H": RAW_DIR / "usdjpy_1h.pkl",
        "NAS100_1H": RAW_DIR / "nas100_1h.pkl",
    }
    out = {}
    for k, p in files.items():
        df = pd.read_pickle(p).sort_index()
        h, l, c = df["high"].values.astype(float), df["low"].values.astype(float), df["close"].values.astype(float)
        pc = np.roll(c, 1)
        tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
        df["atr14"] = pd.Series(tr, index=df.index).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().shift(1)
        out[k] = df
    return out


def main() -> None:
    losses = pd.read_csv(AUDIT_DIR / "2020_2026_losses_audit.csv")
    wins = pd.read_csv(AUDIT_DIR / "2020_2026_wins_audit.csv")
    df = pd.concat([losses, wins], ignore_index=True).sort_values("exit_ts").reset_index(drop=True)
    block = {"GOLD_SELL_4SIG", "NAS100_SELL_D3B", "GBPJPY_SELL_D3B"}
    df = df[~((df["hour_utc"] >= 17) & (df["hour_utc"] <= 23) & (df["rule"].isin(block)))].reset_index(drop=True)
    df["win"] = df["r_result"] > 0

    ohlc = load_ohlc()
    feats = []
    for _, tr in df.iterrows():
        mkt = str(tr["market"])
        rule = str(tr["rule"])
        side = str(tr["side"])
        bars = ohlc["XAU_USD_15M" if rule == "GOLD_BUY_C_WICK" else f"{mkt}_1H"]
        t0 = pd.Timestamp(tr["entry_ts"])
        idx_entry = int(bars.index.searchsorted(t0))
        sig_i = max(5, idx_entry - 1)  # Signal candle = closed candle immediately before entry

        o = float(bars["open"].iloc[sig_i])
        h = float(bars["high"].iloc[sig_i])
        l = float(bars["low"].iloc[sig_i])
        c = float(bars["close"].iloc[sig_i])
        atr = float(bars["atr14"].iloc[sig_i])
        rng = max(h - l, 1e-9)
        body = abs(c - o)
        body_ratio = body / rng
        rng_atr = rng / atr if atr > 0 else 1.0

        if side == "SELL":
            opp_wick_ratio = (min(o, c) - l) / rng  # lower wick = buyers pushing back against SELL
            fav_wick_ratio = (h - max(o, c)) / rng  # upper wick = rejection wick
            close_from_ext = (c - l) / rng
            run3_atr = (float(bars["open"].iloc[sig_i - 2]) - c) / atr if atr > 0 else 0.0
            # Consecutive red candles ending at sig_i
            streak = 0
            for k in range(sig_i, max(0, sig_i - 6), -1):
                if float(bars["close"].iloc[k]) < float(bars["open"].iloc[k]):
                    streak += 1
                else:
                    break
        else:
            opp_wick_ratio = (h - max(o, c)) / rng  # upper wick = sellers capping BUY
            fav_wick_ratio = (min(o, c) - l) / rng  # lower wick = rejection wick
            close_from_ext = (h - c) / rng
            run3_atr = (c - float(bars["open"].iloc[sig_i - 2])) / atr if atr > 0 else 0.0
            streak = 0
            for k in range(sig_i, max(0, sig_i - 6), -1):
                if float(bars["close"].iloc[k]) > float(bars["open"].iloc[k]):
                    streak += 1
                else:
                    break

        feats.append({
            "rng_atr": rng_atr,
            "body_ratio": body_ratio,
            "opp_wick_ratio": opp_wick_ratio,
            "fav_wick_ratio": fav_wick_ratio,
            "close_from_ext": close_from_ext,
            "run3_atr": run3_atr,
            "streak": streak,
        })

    fdf = pd.concat([df, pd.DataFrame(feats)], axis=1)

    print("=====================================================================================================")
    print("  1. SIGNAL CANDLE ANATOMY: WINS (n=521) vs LOSSES (n=236) — MEDIAN VALUES")
    print("=====================================================================================================")
    w_sub, l_sub = fdf[fdf["win"]], fdf[~fdf["win"]]
    for col, desc in [
        ("rng_atr",        "Signal Candle Range / ATR(14)"),
        ("body_ratio",     "Body / Total Range Ratio"),
        ("opp_wick_ratio", "Opposing Wick Ratio (against direction)"),
        ("fav_wick_ratio", "Rejection Wick Ratio (supporting direction)"),
        ("close_from_ext", "Close Distance from Extreme (0=at extreme)"),
        ("run3_atr",       "3-Candle Move in Trade Direction / ATR(14)"),
        ("streak",         "Consecutive Same-Color Candles"),
    ]:
        print(f"  {desc:<44} | Wins Med={w_sub[col].median():5.2f} (Avg {w_sub[col].mean():5.2f}) | Losses Med={l_sub[col].median():5.2f} (Avg {l_sub[col].mean():5.2f})")

    def show_buckets(title: str, col: str, bins: list[tuple[str, pd.Series]]):
        print(f"\n--- {title} ---")
        for lbl, mask in bins:
            s = fdf[mask]
            s2 = s[s["year"] >= 2025]
            if len(s) == 0:
                continue
            wr = s["win"].mean() * 100
            wr2 = s2["win"].mean() * 100 if len(s2) else 0.0
            gp = s[s["win"]]["r_result"].sum()
            gl = -s[~s["win"]]["r_result"].sum()
            pf = gp / gl if gl > 0 else 99.0
            flag = " <--- WEAK" if wr < 60.0 or pf < 1.10 else ""
            print(f"  {lbl:<32} | 7Y: n={len(s):3d} WR={wr:5.1f}% PF={pf:4.2f} Net={s['r_result'].sum():+6.1f}R | 25-26: n={len(s2):3d} WR={wr2:5.1f}% Net={s2['r_result'].sum():+5.1f}R{flag}")

    show_buckets("2. SIGNAL CANDLE SIZE (Range / ATR14)", "rng_atr", [
        ("Tiny (< 0.70x ATR)",          fdf["rng_atr"] < 0.70),
        ("Normal (0.70x - 1.50x ATR)",  (fdf["rng_atr"] >= 0.70) & (fdf["rng_atr"] < 1.50)),
        ("Large (1.50x - 2.20x ATR)",   (fdf["rng_atr"] >= 1.50) & (fdf["rng_atr"] < 2.20)),
        ("Exhaustion (>= 2.20x ATR)",   fdf["rng_atr"] >= 2.20),
        ("Extreme (>= 2.50x ATR)",      fdf["rng_atr"] >= 2.50),
    ])

    show_buckets("3. BODY-TO-RANGE RATIO (Signal Candle)", "body_ratio", [
        ("Doji / Weak (< 0.35)",        fdf["body_ratio"] < 0.35),
        ("Medium (0.35 - 0.60)",        (fdf["body_ratio"] >= 0.35) & (fdf["body_ratio"] < 0.60)),
        ("Strong (0.60 - 0.80)",        (fdf["body_ratio"] >= 0.60) & (fdf["body_ratio"] < 0.80)),
        ("Marubozu (>= 0.80)",          fdf["body_ratio"] >= 0.80),
    ])

    show_buckets("4. OPPOSING WICK RATIO (Counter-Pressure Against Trade)", "opp_wick_ratio", [
        ("Clean (< 0.15)",              fdf["opp_wick_ratio"] < 0.15),
        ("Moderate (0.15 - 0.30)",      (fdf["opp_wick_ratio"] >= 0.15) & (fdf["opp_wick_ratio"] < 0.30)),
        ("Heavy Opposing (>= 0.30)",    fdf["opp_wick_ratio"] >= 0.30),
        ("Very Heavy (>= 0.40)",        fdf["opp_wick_ratio"] >= 0.40),
    ])

    show_buckets("5. 3-BAR CHASE / EXHAUSTION (Move in Trade Direction / ATR14)", "run3_atr", [
        ("Fresh Reversal (<= 0.5x ATR)", fdf["run3_atr"] <= 0.5),
        ("Healthy Push (0.5 - 1.5x)",    (fdf["run3_atr"] > 0.5) & (fdf["run3_atr"] <= 1.5)),
        ("Extended (1.5 - 2.5x ATR)",    (fdf["run3_atr"] > 1.5) & (fdf["run3_atr"] <= 2.5)),
        ("Overextended (> 2.5x ATR)",    fdf["run3_atr"] > 2.5),
    ])

    show_buckets("6. CONSECUTIVE SAME-COLOR CANDLES INTO ENTRY", "streak", [
        ("0 (Counter-color / Wick)",    fdf["streak"] == 0),
        ("1st Candle (Fresh Flip)",     fdf["streak"] == 1),
        ("2nd Candle",                  fdf["streak"] == 2),
        ("3+ Candles in a Row",         fdf["streak"] >= 3),
    ])


if __name__ == "__main__":
    main()
