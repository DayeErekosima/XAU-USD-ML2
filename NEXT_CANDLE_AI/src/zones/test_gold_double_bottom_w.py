"""Strictly-Causal 2020-2026 Backtest: Gold (XAU/USD) 1H Double-Bottom / W-Reversal Systems.

Tests two entry families on 1H XAU/USD (2020-2026 & 2025-2026):
  W1 (Early Bottom Reversal): Second low tests a confirmed prior 1H swing low L1
      (separated by 6..72h with a middle peak >= 0.8*ATR above L1), followed immediately
      by a Solid Bullish Engulfing or Strong Bullish Reversal candle.
  W2 (Neckline Breakout): Confirmed W (L1 -> Peak M -> L2) where price breaks and closes
      above the middle peak M.

All variants tested with:
  - Strict causal swing confirmation (no future bars)
  - Spread + slippage ($0.30 round-trip)
  - Non-overlapping 1 trade at a time
  - Fast Gold BUY exit: SL 0.40%, 50% off @ +0.25% + BE, TP 0.60%, 24h max hold
  - Medium Gold BUY exit: SL 0.60%, 50% off @ +0.42% + BE, TP 1.20%, 48h max hold
  - Win bar: >= 60.0% WR & PF > 1.00 across 7Y (2020-2026) and 2Y (2025-2026)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/NEXT_CANDLE_AI/data/raw")
COST_USD = 0.30  # realistic OANDA XAU/USD spread + slippage round-trip


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df1 = pd.read_pickle(RAW_DIR / "xauusd_1h.pkl")
    df4 = pd.read_pickle(RAW_DIR / "xauusd_4h.pkl")
    for df in (df1, df4):
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
    df1 = df1.sort_index()
    df4 = df4.sort_index()
    return df1, df4


def atr14(df: pd.DataFrame) -> np.ndarray:
    h = df["high"].values.astype(float)
    l = df["low"].values.astype(float)
    c = df["close"].values.astype(float)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().values


def build_h4_bull_aligned(df1: pd.DataFrame, df4: pd.DataFrame) -> np.ndarray:
    c4 = df4["close"].astype(float)
    ema20 = c4.ewm(span=20, adjust=False).mean()
    ema50 = c4.ewm(span=50, adjust=False).mean()
    bull4 = (ema20 > ema50).astype(float)
    # Shift by 1 so 1H bar only sees ALREADY CLOSED 4H bars (strictly causal)
    bull4_closed = bull4.shift(1).reindex(df1.index, method="ffill").fillna(0.0)
    return bull4_closed.values > 0.5


def causal_swing_lows(low: np.ndarray, left: int = 4, right: int = 4) -> list[tuple[int, int, float]]:
    """Return list of (swing_idx, confirmed_at_idx, low_price) strictly causal."""
    n = len(low)
    swings: list[tuple[int, int, float]] = []
    for idx in range(left, n - right):
        val = low[idx]
        if val <= np.min(low[idx - left : idx]) and val < np.min(low[idx + 1 : idx + right + 1]):
            swings.append((idx, idx + right, float(val)))
    return swings


def detect_w_signals(df1: pd.DataFrame, h4_bull: np.ndarray) -> dict[str, np.ndarray]:
    n = len(df1)
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    atr = atr14(df1)
    rng = np.maximum(h - l, 1e-6)
    body = np.abs(c - o)
    po, pc = np.roll(o, 1), np.roll(c, 1)

    solid_be = (
        (pc < po) & (c > o) & (o <= pc + 0.15) & (c >= po)
        & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)
    )
    strong_green = (c > o) & ((body / rng) >= 0.60) & (((h - c) / rng) <= 0.25)

    swings = causal_swing_lows(l, left=4, right=4)
    # Map confirmed_at_idx -> list of (swing_idx, price)
    confirmed_by: dict[int, list[tuple[int, float]]] = {}
    for s_idx, conf_idx, price in swings:
        confirmed_by.setdefault(conf_idx, []).append((s_idx, price))

    # Masks
    masks = {
        "W1A_Early_SolidBE_AllTrends": np.zeros(n, dtype=bool),
        "W1B_Early_SolidBE_4HBull": np.zeros(n, dtype=bool),
        "W1C_Early_SolidBE_4HBear_CounterTrend": np.zeros(n, dtype=bool),
        "W1D_Early_SweepReclaim_SolidBE_All": np.zeros(n, dtype=bool),
        "W1E_Early_StrongGreen_All": np.zeros(n, dtype=bool),
        "W1F_Early_StrongGreen_4HBull": np.zeros(n, dtype=bool),
        "W2A_NecklineBreak_All": np.zeros(n, dtype=bool),
        "W2B_NecklineBreak_4HBull": np.zeros(n, dtype=bool),
        "W2C_NecklineBreak_SolidGreen_All": np.zeros(n, dtype=bool),
        "W2D_NecklineBreak_SolidGreen_4HBull": np.zeros(n, dtype=bool),
    }

    known_lows: list[tuple[int, float]] = []
    # Pending W setups waiting for neckline break: (l1_idx, l2_idx, l1_px, l2_px, neckline, expire_idx)
    pending_w: list[tuple[int, int, float, float, float, int]] = []

    for i in range(20, n):
        if i in confirmed_by:
            for s_idx, s_px in confirmed_by[i]:
                # Check if this newly confirmed low completes a W with an earlier known low L1
                a_now = atr[i]
                if np.isfinite(a_now) and a_now > 0:
                    for l1_idx, l1_px in reversed(known_lows):
                        gap = s_idx - l1_idx
                        if gap < 6:
                            continue
                        if gap > 72:
                            break
                        if abs(s_px - l1_px) <= 0.45 * a_now:
                            neck = float(np.max(h[l1_idx : s_idx + 1]))
                            height = neck - min(l1_px, s_px)
                            # Ensure price hasn't broken well below L1 in between, and height >= 0.8 ATR
                            min_between = float(np.min(l[l1_idx : s_idx + 1]))
                            if height >= 0.80 * a_now and min_between >= min(l1_px, s_px) - 0.15 * a_now:
                                pending_w.append((l1_idx, s_idx, l1_px, s_px, neck, i + 36))
                                break
                known_lows.append((s_idx, s_px))
                if len(known_lows) > 40:
                    known_lows = known_lows[-40:]

        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue

        # --- W1: Early Bottom Reversal at L2 (like today's 16:00 UTC Solid BE!) ---
        if solid_be[i] or strong_green[i]:
            # Look back 2 bars for the L2 low test (current bar or previous bar dipped to L1)
            recent_low = float(np.min(l[max(0, i - 2) : i + 1]))
            matched_l1 = None
            swept = False
            for l1_idx, l1_px in reversed(known_lows):
                gap = i - l1_idx
                if gap < 6:
                    continue
                if gap > 72:
                    break
                # L2 tests L1 within +/- 0.40 ATR and closes above L1
                if abs(recent_low - l1_px) <= 0.40 * a and c[i] > l1_px:
                    neck = float(np.max(h[l1_idx : i - 1])) if i - 1 > l1_idx else h[i]
                    if (neck - l1_px) >= 0.80 * a:
                        # No deep breakdown between L1 and L2
                        if float(np.min(l[l1_idx : i - 1])) >= l1_px - 0.35 * a:
                            matched_l1 = (l1_idx, l1_px)
                            swept = recent_low < l1_px
                            break
            if matched_l1 is not None:
                if solid_be[i]:
                    masks["W1A_Early_SolidBE_AllTrends"][i] = True
                    if h4_bull[i]:
                        masks["W1B_Early_SolidBE_4HBull"][i] = True
                    else:
                        masks["W1C_Early_SolidBE_4HBear_CounterTrend"][i] = True
                    if swept:
                        masks["W1D_Early_SweepReclaim_SolidBE_All"][i] = True
                if strong_green[i]:
                    masks["W1E_Early_StrongGreen_All"][i] = True
                    if h4_bull[i]:
                        masks["W1F_Early_StrongGreen_4HBull"][i] = True

        # --- W2: Neckline Breakout ---
        still_pending = []
        triggered_neck = False
        for item in pending_w:
            l1_idx, l2_idx, l1_px, l2_px, neck, exp_idx = item
            if i > exp_idx:
                continue
            # Cancel if price makes a new low below the W bottom
            if l[i] < min(l1_px, l2_px) - 0.15 * a:
                continue
            if c[i] > neck + 0.05 * a and c[i - 1] <= neck + 0.05 * a:
                triggered_neck = True
                continue
            still_pending.append(item)
        pending_w = still_pending

        if triggered_neck:
            masks["W2A_NecklineBreak_All"][i] = True
            if h4_bull[i]:
                masks["W2B_NecklineBreak_4HBull"][i] = True
            if strong_green[i]:
                masks["W2C_NecklineBreak_SolidGreen_All"][i] = True
                if h4_bull[i]:
                    masks["W2D_NecklineBreak_SolidGreen_4HBull"][i] = True

    return masks


@dataclass
class ExitSpec:
    name: str
    sl_pct: float
    tp1_pct: float
    tp2_pct: float
    max_hold: int


def simulate(df1: pd.DataFrame, mask: np.ndarray, exit_spec: ExitSpec, start_year: int) -> dict:
    o = df1["open"].values.astype(float)
    h = df1["high"].values.astype(float)
    l = df1["low"].values.astype(float)
    c = df1["close"].values.astype(float)
    ts = df1.index
    n = len(df1)

    trades_r: list[float] = []
    holds: list[int] = []
    busy_until = -1

    for i in range(n - 2):
        if i <= busy_until:
            continue
        if not mask[i]:
            continue
        if ts[i].year < start_year:
            continue

        entry_idx = i + 1
        entry = o[entry_idx]
        sl_dist = entry * exit_spec.sl_pct
        if sl_dist <= 0:
            continue
        sl = entry - sl_dist
        tp1 = entry + entry * exit_spec.tp1_pct
        tp2 = entry + entry * exit_spec.tp2_pct
        cost_r = COST_USD / sl_dist

        half_closed = False
        cur_sl = sl
        pnl_r = 0.0
        exit_idx = min(n - 1, entry_idx + exit_spec.max_hold)

        for j in range(entry_idx, exit_idx + 1):
            # Conservative intrabar ordering: SL checked before TP
            if l[j] <= cur_sl:
                if half_closed:
                    pnl_r = 0.5 * ((tp1 - entry) / sl_dist) - cost_r
                else:
                    pnl_r = -1.0 - cost_r
                exit_idx = j
                break
            if not half_closed and h[j] >= tp1:
                half_closed = True
                cur_sl = entry
            if h[j] >= tp2:
                pnl_r = 0.5 * ((tp1 - entry) / sl_dist) + 0.5 * ((tp2 - entry) / sl_dist) - cost_r
                exit_idx = j
                break
        else:
            rem_r = (c[exit_idx] - entry) / sl_dist
            if half_closed:
                pnl_r = 0.5 * ((tp1 - entry) / sl_dist) + 0.5 * rem_r - cost_r
            else:
                pnl_r = rem_r - cost_r

        trades_r.append(pnl_r)
        holds.append(exit_idx - entry_idx + 1)
        busy_until = exit_idx

    arr = np.array(trades_r, dtype=float)
    if len(arr) == 0:
        return {"n": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "dd": 0.0, "avg_h": 0.0}
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    wr = len(wins) / len(arr) * 100.0
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    return {
        "n": len(arr),
        "wr": wr,
        "pf": pf,
        "net_r": float(arr.sum()),
        "dd": dd,
        "avg_h": float(np.mean(holds)),
    }


def main() -> None:
    df1, df4 = load_data()
    h4_bull = build_h4_bull_aligned(df1, df4)
    masks = detect_w_signals(df1, h4_bull)

    exits = [
        ExitSpec("FAST (0.40% SL / +0.25% BE / +0.60% TP / 24h)", 0.0040, 0.0025, 0.0060, 24),
        ExitSpec("MED  (0.60% SL / +0.42% BE / +1.20% TP / 48h)", 0.0060, 0.0042, 0.0120, 48),
    ]

    for ex in exits:
        print(f"\n=== {ex.name} ===")
        print(f"{'Variant':<42} | {'2020-2026 (7Y)':<34} | {'2025-2026 (2Y)':<30} | Verdict")
        print("-" * 124)
        for name, m in masks.items():
            r7 = simulate(df1, m, ex, 2020)
            r2 = simulate(df1, m, ex, 2025)
            p7 = r7["n"] >= 15 and r7["wr"] >= 60.0 and r7["pf"] > 1.05
            p2 = r2["n"] >= 5 and r2["wr"] >= 60.0 and r2["pf"] > 1.05
            verdict = "PASS BOTH" if (p7 and p2) else ("PASS 7Y" if p7 else ("PASS 2Y" if p2 else "FAIL"))
            s7 = f"{r7['n']:3d} · {r7['wr']:5.1f}% · PF {r7['pf']:4.2f} · {r7['net_r']:+5.1f}R"
            s2 = f"{r2['n']:3d} · {r2['wr']:5.1f}% · PF {r2['pf']:4.2f} · {r2['net_r']:+5.1f}R"
            print(f"{name:<42} | {s7:<34} | {s2:<30} | {verdict}")


if __name__ == "__main__":
    main()
