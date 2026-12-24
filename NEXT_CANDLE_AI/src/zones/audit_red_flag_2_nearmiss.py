"""Red Flag #2 Audit: Near-Miss Losses (MFE >= +0.50R before Full SL) & Exact OHLC Re-Simulation.

First inspects the 60 near-miss losses from 2020_2026_losses_audit.csv by rule and MFE bucket.
Then re-simulates ALL 823 trades (wins + losses!) on exact OHLC bars across 5 management variants:
  V0: Current Live Baseline (50% @ +0.70R + BE; EU SELL @ +1.00R + BE; Gold Buy A/B/C @ +0.625R + BE)
  V1: Standardize EU SELL to +0.70R Partial+BE (same as all other rules)
  V2: Early BE Shield @ +0.50R (move SL -> BE at +0.50R, keep 50% partial @ +0.70R)
  V3: Earlier Partial+BE @ +0.55R (take 50% + BE at +0.55R on all 72h swing rules)
  V4: Half-Risk Shield @ +0.50R (at +0.50R tighten SL from -1.0R -> -0.50R; keep 50% @ +0.70R + BE)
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


def load_bars() -> dict[str, pd.DataFrame]:
    return {
        "XAU_USD_1H": pd.read_pickle(RAW_DIR / "xauusd_1h.pkl").sort_index(),
        "XAU_USD_15M": pd.read_pickle(RAW_DIR / "xauusd_15m.pkl").sort_index(),
        "EUR_USD_1H": pd.read_pickle(EU_DATA / "eurusd_1h.pkl").sort_index(),
        "GBP_JPY_1H": pd.read_pickle(GJ_DATA / "gbpjpy_1h.pkl").sort_index(),
        "USD_JPY_1H": pd.read_pickle(RAW_DIR / "usdjpy_1h.pkl").sort_index(),
        "NAS100_1H": pd.read_pickle(RAW_DIR / "nas100_1h.pkl").sort_index(),
    }


def friction(market: str) -> tuple[float, float, float]:
    # Returns (half_spread, slip, be_buf) in raw price units
    if market == "XAU_USD":
        return 0.175, 0.15, 0.20
    if market == "EUR_USD":
        return 0.00005, 0.00002, 0.00002
    if market == "GBP_JPY":
        return 0.0125, 0.005, 0.005
    if market == "USD_JPY":
        return 0.005, 0.002, 0.002
    return 0.75, 0.50, 0.50  # NAS100


def resim_all(trades: pd.DataFrame, bars: dict[str, pd.DataFrame], variant: str) -> pd.DataFrame:
    out_rows = []
    for _, tr in trades.iterrows():
        mkt = str(tr["market"])
        rule = str(tr["rule"])
        side = str(tr["side"])
        is_15m = rule == "GOLD_BUY_C_WICK"
        df = bars["XAU_USD_15M" if is_15m else f"{mkt}_1H"]

        t0 = pd.Timestamp(tr["entry_ts"])
        idx0 = int(df.index.searchsorted(t0))
        if idx0 >= len(df) - 1:
            continue

        entry = float(tr["entry_price"])
        sl0 = float(tr["stop_loss"])
        tp0 = float(tr["take_profit"])
        sd = abs(entry - sl0)
        mult = float(tr["size_mult"])
        ho, slip, be_buf = friction(mkt)

        # Determine original partial R & max_hold bars
        if rule == "EURUSD_SELL_D3B":
            base_part_r = 1.00
            max_bars = 72
        elif rule in ("GOLD_BUY_A_ENG", "GOLD_BUY_B_REJ"):
            base_part_r = 0.25 / 0.40  # 0.625R
            max_bars = 24
        elif rule == "GOLD_BUY_C_WICK":
            base_part_r = 0.25 / 0.40  # 0.625R
            max_bars = 96
        elif rule == "GOLD_BUY_D_IHS":
            base_part_r = 0.42 / 0.60  # 0.70R
            max_bars = 48
        else:
            base_part_r = 0.70
            max_bars = 72

        part_r = base_part_r
        early_be_r = None
        half_shield_r = None

        if variant == "V1_EU_070":
            if rule == "EURUSD_SELL_D3B":
                part_r = 0.70
        elif variant == "V2_BE_AT_050":
            if rule == "EURUSD_SELL_D3B":
                part_r = 0.70
            early_be_r = 0.50
        elif variant == "V3_PART_AT_055":
            part_r = min(base_part_r, 0.55)
        elif variant == "V4_HALF_SL_AT_050":
            if rule == "EURUSD_SELL_D3B":
                part_r = 0.70
            half_shield_r = 0.50

        o_arr = df["open"].values
        h_arr = df["high"].values
        l_arr = df["low"].values
        c_arr = df["close"].values

        p_done = False
        real_r = 0.0
        rem = 1.0
        cur_sl = sl0
        ej = min(len(df) - 1, idx0 + max_bars)
        ep = None
        is_limit = str(tr["order_type"]).startswith("LIMIT")
        start_j = idx0

        if is_limit:
            if side == "BUY" and (l_arr[idx0] - ho) <= cur_sl:
                ep = cur_sl - slip
                ej = idx0
            start_j = idx0 + 1

        if ep is None:
            for j in range(start_j, ej + 1):
                if side == "SELL":
                    ask_h = h_arr[j] + ho
                    ask_l = l_arr[j] + ho
                    if ask_h >= cur_sl:
                        ep = cur_sl + slip; ej = j; break
                    if ask_l <= tp0:
                        ep = tp0; ej = j; break
                    if half_shield_r is not None and not p_done and ask_l <= entry - half_shield_r * sd:
                        cur_sl = min(cur_sl, entry + 0.50 * sd)
                    if early_be_r is not None and not p_done and ask_l <= entry - early_be_r * sd:
                        cur_sl = min(cur_sl, entry - be_buf)
                    if not p_done and ask_l <= entry - part_r * sd:
                        real_r += 0.5 * part_r; rem = 0.5; p_done = True; cur_sl = entry - be_buf
                else:
                    bid_l = l_arr[j] - ho
                    bid_h = h_arr[j] - ho
                    if bid_l <= cur_sl:
                        ep = cur_sl - slip; ej = j; break
                    if bid_h >= tp0:
                        ep = tp0; ej = j; break
                    if half_shield_r is not None and not p_done and bid_h >= entry + half_shield_r * sd:
                        cur_sl = max(cur_sl, entry - 0.50 * sd)
                    if early_be_r is not None and not p_done and bid_h >= entry + early_be_r * sd:
                        cur_sl = max(cur_sl, entry + be_buf)
                    if not p_done and bid_h >= entry + part_r * sd:
                        real_r += 0.5 * part_r; rem = 0.5; p_done = True; cur_sl = entry + be_buf

        if ep is None:
            ep = (c_arr[ej] + ho + slip) if side == "SELL" else (c_arr[ej] - ho - slip)

        r_1x = real_r + rem * (((entry - ep) if side == "SELL" else (ep - entry)) / sd)
        out_rows.append({
            "rule": rule, "market": mkt, "year": int(tr["year"]),
            "exit_ts": df.index[ej], "r": r_1x * mult,
        })
    return pd.DataFrame(out_rows)


def stats(df: pd.DataFrame) -> str:
    n = len(df)
    wr = (df["r"] > 0).mean() * 100.0
    gp = df[df["r"] > 0]["r"].sum()
    gl = -df[df["r"] <= 0]["r"].sum()
    pf = gp / gl if gl > 0 else 99.0
    net = df["r"].sum()
    eq = df.sort_values("exit_ts")["r"].cumsum().values
    eq0 = np.insert(eq, 0, 0.0)
    dd = float(np.max(np.maximum.accumulate(eq0) - eq0))
    return f"n={n:3d} WR={wr:5.1f}% PF={pf:4.2f} Net={net:+6.1f}R DD={dd:4.1f}R"


def main() -> None:
    losses = pd.read_csv(AUDIT_DIR / "2020_2026_losses_audit.csv")
    wins = pd.read_csv(AUDIT_DIR / "2020_2026_wins_audit.csv")
    all_t = pd.concat([losses, wins], ignore_index=True).sort_values("trade_num").reset_index(drop=True)

    nm = losses[losses["mfe_r"] >= 0.50]
    print("=====================================================================================================")
    print("  RED FLAG #2: NEAR-MISS LOSSES (MFE >= +0.50R BEFORE HITTING FULL SL)")
    print("=====================================================================================================")
    print(f"  Total Near-Miss Losses: {len(nm)} / {len(losses)} ({len(nm)/len(losses)*100:.1f}% of all losses)")
    print(f"    MFE 0.50R - 0.59R : {int(((nm['mfe_r'] >= 0.50) & (nm['mfe_r'] < 0.60)).sum())}")
    print(f"    MFE 0.60R - 0.69R : {int(((nm['mfe_r'] >= 0.60) & (nm['mfe_r'] < 0.70)).sum())}")
    print(f"    MFE >= 0.70R      : {int((nm['mfe_r'] >= 0.70).sum())}  (mostly EURUSD_SELL_D3B waiting for +1.0R!)")
    print("\n  Near-Miss Losses by Rule:")
    print(nm.groupby(["rule", "market"]).agg(nm_losses=("r_result", "count"), tot_r=("r_result", "sum"), avg_mfe=("mfe_r", "mean"), max_mfe=("mfe_r", "max")).sort_values("nm_losses", ascending=False).to_string())

    bars = load_bars()
    variants = [
        ("V0_BASELINE",       "Current Baseline (+0.70R / EU SELL +1.00R)"),
        ("V1_EU_070",         "V1: Standardize EU SELL to +0.70R Partial+BE"),
        ("V2_BE_AT_050",      "V2: Early BE Shield @ +0.50R (+ EU 0.70R)"),
        ("V3_PART_AT_055",    "V3: Earlier 50% Partial+BE @ +0.55R (All)"),
        ("V4_HALF_SL_AT_050", "V4: Half-Risk Shield (-0.5R SL @ +0.50R)"),
    ]

    print("\n=====================================================================================================")
    print("  EXACT OHLC RE-SIMULATION ACROSS ALL 823 TRADES (WINS + LOSSES)")
    print("=====================================================================================================")
    res_map = {}
    for code, label in variants:
        rdf = resim_all(all_t, bars, code)
        res_map[code] = rdf
        r25 = rdf[rdf["year"] >= 2025]
        print(f"  {label:<44} | 7Y: {stats(rdf)} | 25-26: {stats(r25)}")

    print("\n--- ZOOM IN: EURUSD_SELL_D3B & NAS100_SELL_D3B ---")
    for target_rule in ["EURUSD_SELL_D3B", "NAS100_SELL_D3B", "GOLD_SELL_4SIG"]:
        print(f"\n  [{target_rule}]")
        for code, label in variants:
            sub = res_map[code][res_map[code]["rule"] == target_rule]
            sub25 = sub[sub["year"] >= 2025]
            print(f"    {code:<20} | 7Y: {stats(sub)} | 25-26: {stats(sub25)}")


if __name__ == "__main__":
    main()
