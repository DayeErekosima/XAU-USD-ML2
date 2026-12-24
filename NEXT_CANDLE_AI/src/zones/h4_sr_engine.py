"""Quantitative Rule-Based H4 Support & Resistance Zone Detection Engine for XAU/USD.

Strictly causal (zero look-ahead), modular, configurable, and free of ML.
Designed as the H4 structural foundation for a multi-timeframe system:
  H4 (S/R Zones) -> H1 (Direction/Context) -> M15 (Setup) -> M5 (Entry Confirmation).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ZoneConfig:
    """All configurable parameters for H4 Support & Resistance zone detection."""
    atr_period: int = 14
    swing_left: int = 6                 # Supports 6, 7, 8 (or any positive int)
    swing_right: int = 6                # Confirmation delay: swing at i available at i + swing_right
    lookback_bars: int = 400            # Historical H4 bars scanned (~66–95 trading days)
    cluster_eps_atr: float = 0.25       # Initial clustering tolerance: 0.25 * ATR_H4
    max_cluster_width_atr: float = 0.50 # Hard diameter cap (no chain clustering)
    min_swings_per_zone: int = 3        # Minimum distinct swing points k >= 3
    wick_tol_atr: float = 0.10          # Extra ATR tolerance around zone for wick consistency
    reaction_bars: int = 3              # Subsequent H4 candles to measure rejection strength
    break_buffer_atr: float = 0.10      # Decisive close buffer beyond zone boundary
    min_zone_width_atr: float = 0.05    # Minimum rendered zone thickness if B_med == W_med
    dedupe_overlap_ratio: float = 0.40  # Suppress duplicate/heavily overlapping same-type zones
    weights: dict[str, float] = field(
        default_factory=lambda: {"S": 0.25, "T": 0.20, "W": 0.20, "B": 0.15, "R": 0.20}
    )


# ==================== 1. ATR (Wilder's Smoothing) ====================

def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate ATR(period) using Wilder's smoothing (alpha = 1 / period).

    TR_i = max(H_i - L_i, |H_i - C_{i-1}|, |L_i - C_{i-1}|)
    """
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Wilder's RMA initialized with simple mean of first `period` TR values
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    atr.name = f"atr_{period}"
    return atr


# ==================== 2. Candle Features ====================

def calculate_candle_features(df: pd.DataFrame, atr_period: int = 14) -> pd.DataFrame:
    """Compute causal candle body, upper wick, lower wick, and Wilder ATR(14)."""
    out = df[["open", "high", "low", "close"]].astype(float).copy()
    oc_max = np.maximum(out["open"].values, out["close"].values)
    oc_min = np.minimum(out["open"].values, out["close"].values)

    out["body"] = np.abs(out["close"].values - out["open"].values)
    out["upper_wick"] = out["high"].values - oc_max
    out["lower_wick"] = oc_min - out["low"].values
    out["atr_14"] = calculate_atr(out, period=atr_period)
    return out


# ==================== 3. Causal Swing-Point Detection ====================

def detect_swing_points(
    df: pd.DataFrame,
    left: int = 6,
    right: int = 6,
) -> pd.DataFrame:
    """Identify strictly causal swing highs and swing lows.

    A swing at bar index `i` requires `left` bars before it and `right` bars after it,
    and ONLY becomes available at `confirmed_idx = i + right` (once bar `i + right` has closed).
    """
    n = len(df)
    if n < left + right + 1:
        return pd.DataFrame(
            columns=[
                "swing_type", "bar_idx", "swing_ts", "confirmed_idx", "confirmed_ts",
                "wick_extreme", "body_boundary", "open", "high", "low", "close",
            ]
        )

    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    opens = df["open"].values.astype(float)
    closes = df["close"].values.astype(float)
    idx_ts = df.index

    rows: list[dict[str, Any]] = []
    for i in range(left, n - right):
        l_highs = highs[i - left : i]
        r_highs = highs[i + 1 : i + right + 1]
        if highs[i] > np.max(l_highs) and highs[i] > np.max(r_highs):
            rows.append({
                "swing_type": "resistance",
                "bar_idx": i,
                "swing_ts": idx_ts[i],
                "confirmed_idx": i + right,
                "confirmed_ts": idx_ts[i + right],
                "wick_extreme": float(highs[i]),
                "body_boundary": float(max(opens[i], closes[i])),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
            })

        l_lows = lows[i - left : i]
        r_lows = lows[i + 1 : i + right + 1]
        if lows[i] < np.min(l_lows) and lows[i] < np.min(r_lows):
            rows.append({
                "swing_type": "support",
                "bar_idx": i,
                "swing_ts": idx_ts[i],
                "confirmed_idx": i + right,
                "confirmed_ts": idx_ts[i + right],
                "wick_extreme": float(lows[i]),
                "body_boundary": float(min(opens[i], closes[i])),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
            })

    return pd.DataFrame(rows)


# ==================== 4. ATR-Normalised Non-Chaining Clustering ====================

def cluster_swing_points(
    swings: pd.DataFrame,
    atr_ref: float,
    *,
    eps_atr: float = 0.25,
    max_width_atr: float = 0.50,
    min_points: int = 3,
) -> list[pd.DataFrame]:
    """Diameter-bounded, non-chaining clustering of swing wick extremes.

    Algorithm (greedy dense-window partitioning):
      1. Sort swing points by `wick_extreme`.
      2. Find the densest valid window `[p_a, p_b]` satisfying:
           - Adjacent gap <= eps = eps_atr * atr_ref
           - Total cluster width (max - min) <= max_width = max_width_atr * atr_ref
           - Size k >= min_points
         (Tie-break by tighter dispersion, then more recent swings.)
      3. Extract that cluster, remove its points so no swing belongs to two clusters,
         and repeat until no valid cluster with k >= min_points remains.
    Guarantees zero chain clustering and strict `ClusterWidth <= max_width_atr * ATR`.
    """
    if swings.empty or not np.isfinite(atr_ref) or atr_ref <= 0 or len(swings) < min_points:
        return []

    eps = eps_atr * atr_ref
    max_w = max_width_atr * atr_ref
    remaining = swings.sort_values("wick_extreme").reset_index(drop=True)
    clusters: list[pd.DataFrame] = []

    while len(remaining) >= min_points:
        prices = remaining["wick_extreme"].values
        best_slice: tuple[int, int] | None = None
        best_key: tuple[int, float, int] = (0, -1e9, -1)

        m = len(prices)
        for i in range(m):
            j = i
            while j + 1 < m and (prices[j + 1] - prices[j]) <= eps and (prices[j + 1] - prices[i]) <= max_w:
                j += 1
            k = j - i + 1
            if k >= min_points:
                width = float(prices[j] - prices[i])
                recency = int(remaining["bar_idx"].iloc[i : j + 1].max())
                key = (k, -width, recency)
                if key > best_key:
                    best_key = key
                    best_slice = (i, j)

        if best_slice is None:
            break

        i0, i1 = best_slice
        clusters.append(remaining.iloc[i0 : i1 + 1].copy().reset_index(drop=True))
        keep_mask = np.ones(len(remaining), dtype=bool)
        keep_mask[i0 : i1 + 1] = False
        remaining = remaining.loc[keep_mask].reset_index(drop=True)

    return clusters


# ==================== 5 & 6. Construct Resistance & Support Zones ====================

def _build_zones_from_clusters(
    clusters: list[pd.DataFrame],
    zone_type: str,
    atr_ref: float,
    cfg: ZoneConfig,
) -> list[dict[str, Any]]:
    zones: list[dict[str, Any]] = []
    min_w = cfg.min_zone_width_atr * atr_ref

    for idx, cl in enumerate(clusters):
        w_vals = cl["wick_extreme"].values.astype(float)
        b_vals = cl["body_boundary"].values.astype(float)
        w_med = float(np.median(w_vals))
        b_med = float(np.median(b_vals))

        if zone_type == "resistance":
            z_low, z_high = min(b_med, w_med), max(b_med, w_med)
        else:
            z_low, z_high = min(w_med, b_med), max(w_med, b_med)

        # Enforce hard max zone width <= max_cluster_width_atr * ATR and minimum thickness
        max_w = cfg.max_cluster_width_atr * atr_ref
        if (z_high - z_low) > max_w:
            if zone_type == "resistance":
                z_low = z_high - max_w
            else:
                z_high = z_low + max_w
        if (z_high - z_low) < min_w:
            mid = 0.5 * (z_low + z_high)
            z_low, z_high = mid - 0.5 * min_w, mid + 0.5 * min_w

        # First valid detection timestamp = when the 3rd (min_swings_per_zone) swing was confirmed!
        conf_sorted = cl.sort_values("confirmed_idx")
        first_det_idx = int(conf_sorted["confirmed_idx"].iloc[cfg.min_swings_per_zone - 1])
        first_det_ts = conf_sorted["confirmed_ts"].iloc[cfg.min_swings_per_zone - 1]

        zones.append({
            "zone_id": f"{'RES' if zone_type == 'resistance' else 'SUP'}_{idx + 1:02d}",
            "zone_type": zone_type,
            "zone_low": round(z_low, 2),
            "zone_high": round(z_high, 2),
            "midpoint": round(0.5 * (z_low + z_high), 2),
            "width": round(z_high - z_low, 2),
            "width_atr": round((z_high - z_low) / max(atr_ref, 1e-6), 3),
            "swing_count": int(len(cl)),
            "cluster_wicks": w_vals,
            "first_detected_idx": first_det_idx,
            "first_detected": first_det_ts,
        })
    return zones


def construct_resistance_zones(
    swing_highs: pd.DataFrame,
    atr_ref: float,
    cfg: ZoneConfig | None = None,
) -> list[dict[str, Any]]:
    """Construct candidate resistance zones Z_R = [B_med, W_med] from clustered swing highs."""
    cfg = cfg or ZoneConfig()
    clusters = cluster_swing_points(
        swing_highs,
        atr_ref,
        eps_atr=cfg.cluster_eps_atr,
        max_width_atr=cfg.max_cluster_width_atr,
        min_points=cfg.min_swings_per_zone,
    )
    return _build_zones_from_clusters(clusters, "resistance", atr_ref, cfg)


def construct_support_zones(
    swing_lows: pd.DataFrame,
    atr_ref: float,
    cfg: ZoneConfig | None = None,
) -> list[dict[str, Any]]:
    """Construct candidate support zones Z_S = [W_med, B_med] from clustered swing lows."""
    cfg = cfg or ZoneConfig()
    clusters = cluster_swing_points(
        swing_lows,
        atr_ref,
        eps_atr=cfg.cluster_eps_atr,
        max_width_atr=cfg.max_cluster_width_atr,
        min_points=cfg.min_swings_per_zone,
    )
    return _build_zones_from_clusters(clusters, "support", atr_ref, cfg)


# ==================== 7. Wick Consistency & Dispersion ====================

def calculate_wick_consistency(
    zone_low: float,
    zone_high: float,
    cluster_wicks: np.ndarray,
    atr_ref: float,
    tol_atr: float = 0.10,
) -> tuple[float, float]:
    """Return (wick_consistency in [0,1], wick_dispersion = sigma_W / ATR_H4)."""
    if len(cluster_wicks) == 0 or atr_ref <= 0:
        return 0.0, 1.0
    tol = tol_atr * atr_ref
    in_tol = (cluster_wicks >= (zone_low - tol)) & (cluster_wicks <= (zone_high + tol))
    consistency = float(np.mean(in_tol))
    sigma_w = float(np.std(cluster_wicks, ddof=0))
    dispersion = float(sigma_w / atr_ref)
    return round(consistency, 4), round(dispersion, 4)


# ==================== 8. Candle-Body Participation ====================

def calculate_body_participation(
    df_window: pd.DataFrame,
    zone_low: float,
    zone_high: float,
) -> tuple[float, float]:
    """Compute (body_overlap, close_density) over candles interacting with [zone_low, zone_high].

    Relevant candles = candles whose full [low, high] range intersects the zone.
    Separates rejection (low close_density, wicks into zone, closes outside)
    from acceptance/consolidation (high close_density & body_overlap inside zone).
    """
    h = df_window["high"].values.astype(float)
    l = df_window["low"].values.astype(float)
    o = df_window["open"].values.astype(float)
    c = df_window["close"].values.astype(float)

    touching = (h >= zone_low) & (l <= zone_high)
    n_rel = int(np.sum(touching))
    if n_rel == 0:
        return 0.0, 0.0

    b_lo = np.minimum(o[touching], c[touching])
    b_hi = np.maximum(o[touching], c[touching])
    body_intersects = (b_hi >= zone_low) & (b_lo <= zone_high)
    close_inside = (c[touching] >= zone_low) & (c[touching] <= zone_high)

    return round(float(np.mean(body_intersects)), 4), round(float(np.mean(close_inside)), 4)


# ==================== 9. Distinct-Visit Rejection Strength ====================

def calculate_rejection_strength(
    df_window: pd.DataFrame,
    zone_low: float,
    zone_high: float,
    zone_type: str,
    atr_series: pd.Series,
    reaction_bars: int = 3,
) -> tuple[float, int, pd.Timestamp | None]:
    """Measure median normalised rejection strength across DISTINCT visits to the zone.

    Contiguous candles touching the zone are merged into a single visit so multi-bar
    interactions are never double-counted. Strictly stays within `df_window`.
    """
    h = df_window["high"].values.astype(float)
    l = df_window["low"].values.astype(float)
    c = df_window["close"].values.astype(float)
    atr = atr_series.values.astype(float)
    ts = df_window.index
    n = len(df_window)

    touching = (h >= zone_low) & (l <= zone_high)
    visits: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if touching[i]:
            j = i
            while j + 1 < n and touching[j + 1]:
                j += 1
            visits.append((i, j))
            i = j + 1
        else:
            i += 1

    if not visits:
        return 0.0, 0, None

    rejections: list[float] = []
    for v_start, v_end in visits:
        after_idx = v_end + reaction_bars
        if after_idx >= n:
            continue
        atr_v = atr[v_end]
        if not np.isfinite(atr_v) or atr_v <= 0:
            continue
        c_after = c[after_idx]
        if zone_type == "resistance":
            p_touch = float(np.max(h[v_start : v_end + 1]))
            rej = (p_touch - c_after) / atr_v
        else:
            p_touch = float(np.min(l[v_start : v_end + 1]))
            rej = (c_after - p_touch) / atr_v
        rejections.append(float(rej))

    med_rej = round(float(np.median(rejections)), 4) if rejections else 0.0
    last_ts = ts[visits[-1][1]]
    return med_rej, len(visits), last_ts


# ==================== 10. Normalised Zone Scoring (0 - 100) ====================

def score_zones(zones_df: pd.DataFrame, cfg: ZoneConfig | None = None) -> pd.DataFrame:
    """Compute normalised component scores [0,1] and overall 0-100 zone score.

    Score = 100 * (0.25*S + 0.20*T + 0.20*W + 0.15*B + 0.20*R)
      - S: Swing-point density (saturates cleanly around 6+ swings)
      - T: Cluster tightness (1 - min(width_atr / max_width_atr, 1) blended with low wick dispersion)
      - W: Wick consistency [0,1]
      - B: Candle-body rejection characteristic (rewards clean rejection: moderate body touch
           with LOW close_density; penalizes high close_density indicating acceptance/chop!)
      - R: Median rejection strength normalised to [0,1] (0 ATR -> 0.0, >= 2.0 ATR -> 1.0)
    """
    cfg = cfg or ZoneConfig()
    if zones_df.empty:
        return zones_df

    df = zones_df.copy()
    w = cfg.weights

    # S: Swing density (3 swings -> 0.50, 6+ swings -> 1.00)
    s_comp = np.clip((df["swing_count"].values - 1.0) / 5.0, 0.0, 1.0)

    # T: Cluster tightness (both narrow zone width and tight wick dispersion)
    w_tight = np.clip(1.0 - (df["width_atr"].values / max(cfg.max_cluster_width_atr, 1e-6)), 0.0, 1.0)
    d_tight = np.clip(1.0 - (df["wick_dispersion"].values / 0.25), 0.0, 1.0)
    t_comp = 0.5 * w_tight + 0.5 * d_tight

    # W: Wick consistency
    w_comp = np.clip(df["wick_consistency"].values, 0.0, 1.0)

    # B: Body rejection quality (penalizes acceptance / excessive close_density!)
    # Ideal rejection: closes stay outside zone (1 - close_density is high), while bodies test edge
    rejection_bias = np.clip(1.0 - df["close_density"].values, 0.0, 1.0)
    body_balance = np.clip(1.0 - np.abs(df["body_overlap"].values - 0.35) / 0.65, 0.0, 1.0)
    b_comp = 0.65 * rejection_bias + 0.35 * body_balance

    # R: Median rejection strength (clipped at [0, 2.0] ATR)
    r_comp = np.clip(df["rejection_strength"].values / 2.0, 0.0, 1.0)

    df["score_S"] = np.round(s_comp, 3)
    df["score_T"] = np.round(t_comp, 3)
    df["score_W"] = np.round(w_comp, 3)
    df["score_B"] = np.round(b_comp, 3)
    df["score_R"] = np.round(r_comp, 3)
    df["zone_score"] = np.round(
        100.0 * (w["S"] * s_comp + w["T"] * t_comp + w["W"] * w_comp + w["B"] * b_comp + w["R"] * r_comp),
        1,
    )
    return df


# ==================== 11. Zone Status & Invalidation ====================

def validate_zone_status(
    df_after: pd.DataFrame,
    zone_low: float,
    zone_high: float,
    zone_type: str,
    atr_series: pd.Series,
    *,
    break_buffer_atr: float = 0.10,
    close_density: float = 0.0,
) -> str:
    """Evaluate zone lifecycle AFTER its first valid detection timestamp.

    Status transitions (broken zones are NEVER deleted, enabling role-reversal tracking):
      - `active`:      No decisive close beyond ZoneBoundary +- BreakBuffer (and low acceptance)
      - `weakened`:    High acceptance (close_density >= 0.45) OR 1 decisive break that later reclaimed
      - `broken`:      1–2 decisive closes beyond buffer with latest close still beyond buffer
      - `invalidated`: >= 3 decisive closes beyond buffer (level clearly abandoned)
    """
    if df_after.empty:
        return "active"

    c = df_after["close"].values.astype(float)
    atr = atr_series.values.astype(float)
    buf = break_buffer_atr * np.where(np.isfinite(atr), atr, np.nanmedian(atr))

    if zone_type == "resistance":
        decisive_breaks = c > (zone_high + buf)
        still_beyond = bool(c[-1] > (zone_high + buf[-1]))
    else:
        decisive_breaks = c < (zone_low - buf)
        still_beyond = bool(c[-1] < (zone_low - buf[-1]))

    n_breaks = int(np.sum(decisive_breaks))
    if n_breaks >= 3:
        return "invalidated"
    if n_breaks >= 1 and still_beyond:
        return "broken"
    if n_breaks >= 1 or close_density >= 0.45:
        return "weakened"
    return "active"


# ==================== Deduplication & Point-in-Time Orchestrator ====================

def _deduplicate_overlapping_zones(df: pd.DataFrame, overlap_ratio: float = 0.40) -> pd.DataFrame:
    """Suppress lower-scored same-type zones that substantially overlap a higher-scored zone."""
    if df.empty:
        return df
    df_sorted = df.sort_values("zone_score", ascending=False).reset_index(drop=True)
    kept: list[int] = []
    for i, row in df_sorted.iterrows():
        dup = False
        for k in kept:
            other = df_sorted.iloc[k]
            if row["zone_type"] != other["zone_type"]:
                continue
            inter = max(0.0, min(row["zone_high"], other["zone_high"]) - max(row["zone_low"], other["zone_low"]))
            min_w = max(min(row["width"], other["width"]), 1e-6)
            if (inter / min_w) >= overlap_ratio:
                dup = True
                break
        if not dup:
            kept.append(i)
    return df_sorted.iloc[kept].reset_index(drop=True)


def detect_h4_zones_at(
    df_h4: pd.DataFrame,
    as_of_idx: int | None = None,
    cfg: ZoneConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly causal point-in-time H4 S/R zone detection at bar index `as_of_idx`.

    Slices `df_h4.iloc[:as_of_idx + 1]` first so NO future bar can ever influence any
    indicator, swing confirmation, cluster, rejection score, or status check.
    Returns `(zones_df, swings_df, features_window_df)`.
    """
    cfg = cfg or ZoneConfig()
    end_idx = (len(df_h4) - 1) if as_of_idx is None else int(as_of_idx)
    causal_df = df_h4.iloc[: end_idx + 1]
    feats_all = calculate_candle_features(causal_df, atr_period=cfg.atr_period)
    window = feats_all.iloc[-cfg.lookback_bars :].copy()

    atr_ref = float(window["atr_14"].iloc[-1])
    if not np.isfinite(atr_ref) or atr_ref <= 0:
        atr_ref = float(window["atr_14"].dropna().iloc[-1])

    swings = detect_swing_points(window, left=cfg.swing_left, right=cfg.swing_right)
    sh = swings[swings["swing_type"] == "resistance"] if not swings.empty else swings
    sl = swings[swings["swing_type"] == "support"] if not swings.empty else swings

    candidates = construct_resistance_zones(sh, atr_ref, cfg) + construct_support_zones(sl, atr_ref, cfg)
    if not candidates:
        empty_cols = [
            "zone_id", "zone_type", "zone_low", "zone_high", "midpoint", "width",
            "swing_count", "wick_consistency", "body_overlap", "close_density",
            "rejection_strength", "zone_score", "first_detected", "last_interaction",
            "interaction_count", "status",
        ]
        return pd.DataFrame(columns=empty_cols), swings, window

    enriched: list[dict[str, Any]] = []
    for z in candidates:
        wc, wd = calculate_wick_consistency(
            z["zone_low"], z["zone_high"], z["cluster_wicks"], atr_ref, tol_atr=cfg.wick_tol_atr
        )
        bo, cd = calculate_body_participation(window, z["zone_low"], z["zone_high"])
        rej, n_visits, last_ts = calculate_rejection_strength(
            window, z["zone_low"], z["zone_high"], z["zone_type"], window["atr_14"], reaction_bars=cfg.reaction_bars
        )
        df_after = window.iloc[z["first_detected_idx"] + 1 :]
        status = validate_zone_status(
            df_after,
            z["zone_low"],
            z["zone_high"],
            z["zone_type"],
            df_after["atr_14"],
            break_buffer_atr=cfg.break_buffer_atr,
            close_density=cd,
        )
        enriched.append({
            "zone_id": z["zone_id"],
            "zone_type": z["zone_type"],
            "zone_low": z["zone_low"],
            "zone_high": z["zone_high"],
            "midpoint": z["midpoint"],
            "width": z["width"],
            "width_atr": z["width_atr"],
            "swing_count": z["swing_count"],
            "wick_consistency": wc,
            "wick_dispersion": wd,
            "body_overlap": bo,
            "close_density": cd,
            "rejection_strength": rej,
            "first_detected": z["first_detected"],
            "last_interaction": last_ts,
            "interaction_count": n_visits,
            "status": status,
        })

    zdf = pd.DataFrame(enriched)
    zdf = score_zones(zdf, cfg)
    zdf = _deduplicate_overlapping_zones(zdf, overlap_ratio=cfg.dedupe_overlap_ratio)

    # Re-number cleanly by score order
    zdf["zone_id"] = [
        f"{'RES' if t == 'resistance' else 'SUP'}_{i + 1:02d}"
        for i, t in enumerate(zdf["zone_type"])
    ]
    ordered_cols = [
        "zone_id", "zone_type", "zone_low", "zone_high", "midpoint", "width",
        "swing_count", "wick_consistency", "body_overlap", "close_density",
        "rejection_strength", "zone_score", "first_detected", "last_interaction",
        "interaction_count", "status",
        "width_atr", "wick_dispersion", "score_S", "score_T", "score_W", "score_B", "score_R",
    ]
    return zdf[ordered_cols], swings, window


# ==================== 12. Interactive Plotly Visualisation ====================

def plot_zones(
    df_window: pd.DataFrame,
    zones_df: pd.DataFrame,
    swings_df: pd.DataFrame | None = None,
    out_html: str | Path | None = None,
    title: str = "XAU/USD H4 Support & Resistance Zones (Rule-Based)",
) -> Any:
    """Render an interactive Plotly H4 candlestick + ATR chart with transparent S/R zone boxes."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        has_plotly = True
    except ImportError:
        has_plotly = False

    if not has_plotly:
        # Standalone interactive Plotly.js HTML fallback (zero pip dependency required)
        x_vals = [str(ts) for ts in df_window.index]
        traces: list[dict[str, Any]] = [
            {
                "type": "candlestick",
                "x": x_vals,
                "open": [round(float(v), 2) for v in df_window["open"]],
                "high": [round(float(v), 2) for v in df_window["high"]],
                "low": [round(float(v), 2) for v in df_window["low"]],
                "close": [round(float(v), 2) for v in df_window["close"]],
                "name": "XAU/USD H4",
                "increasing": {"line": {"color": "#10B981"}},
                "decreasing": {"line": {"color": "#EF4444"}},
                "xaxis": "x",
                "yaxis": "y",
            }
        ]
        if swings_df is not None and not swings_df.empty:
            sh = swings_df[swings_df["swing_type"] == "resistance"]
            sl = swings_df[swings_df["swing_type"] == "support"]
            if not sh.empty:
                traces.append({
                    "type": "scatter", "mode": "markers", "name": "Swing High",
                    "x": [str(ts) for ts in sh["swing_ts"]],
                    "y": [round(float(v), 2) for v in sh["wick_extreme"]],
                    "marker": {"symbol": "triangle-down", "size": 8, "color": "#F87171"},
                })
            if not sl.empty:
                traces.append({
                    "type": "scatter", "mode": "markers", "name": "Swing Low",
                    "x": [str(ts) for ts in sl["swing_ts"]],
                    "y": [round(float(v), 2) for v in sl["wick_extreme"]],
                    "marker": {"symbol": "triangle-up", "size": 8, "color": "#34D399"},
                })
        if "atr_14" in df_window.columns:
            traces.append({
                "type": "scatter", "mode": "lines", "name": "ATR(14)",
                "x": x_vals,
                "y": [None if pd.isna(v) else round(float(v), 2) for v in df_window["atr_14"]],
                "line": {"color": "#38BDF8", "width": 1.5},
                "xaxis": "x", "yaxis": "y2",
            })

        shapes, annotations = [], []
        x_end = str(df_window.index[-1])
        status_alpha = {"active": 0.22, "weakened": 0.14, "broken": 0.09, "invalidated": 0.05}
        status_dash = {"active": "solid", "weakened": "dash", "broken": "dot", "invalidated": "dot"}
        for _, z in zones_df.iterrows():
            is_res = z["zone_type"] == "resistance"
            alpha = status_alpha.get(z["status"], 0.15)
            fill = f"rgba(239,68,68,{alpha})" if is_res else f"rgba(16,185,129,{alpha})"
            line_col = "rgba(248,113,113,0.75)" if is_res else "rgba(52,211,153,0.75)"
            x0 = str(z["first_detected"]) if pd.notna(z["first_detected"]) else x_vals[0]
            shapes.append({
                "type": "rect", "xref": "x", "yref": "y",
                "x0": x0, "x1": x_end, "y0": float(z["zone_low"]), "y1": float(z["zone_high"]),
                "fillcolor": fill,
                "line": {"color": line_col, "width": 1.2, "dash": status_dash.get(z["status"], "solid")},
            })
            annotations.append({
                "x": x_end, "y": float(z["midpoint"]), "xref": "x", "yref": "y",
                "xanchor": "right", "showarrow": False,
                "text": f"{z['zone_id']} [{z['status'].upper()}] ${z['zone_low']:.1f}-${z['zone_high']:.1f} | Score {z['zone_score']:.0f} | Visits {int(z['interaction_count'])} | Rej {z['rejection_strength']:.2f} ATR",
                "font": {"size": 10, "color": "#F8FAFC"},
                "bgcolor": "rgba(12,16,27,0.82)", "bordercolor": line_col, "borderwidth": 1,
            })

        layout = {
            "title": title, "paper_bgcolor": "#090D16", "plot_bgcolor": "#0C101B",
            "font": {"color": "#E2E8F0"}, "height": 820,
            "xaxis": {"rangeslider": {"visible": False}, "gridcolor": "rgba(255,255,255,0.05)"},
            "yaxis": {"domain": [0.24, 1.0], "gridcolor": "rgba(255,255,255,0.06)", "title": "Price ($)"},
            "yaxis2": {"domain": [0.0, 0.20], "gridcolor": "rgba(255,255,255,0.06)", "title": "ATR(14)"},
            "shapes": shapes, "annotations": annotations,
            "legend": {"orientation": "h", "y": 1.04, "x": 1.0, "xanchor": "right"},
        }
        if out_html is not None:
            html = f"""<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head>
<body style="margin:0;background:#090D16;"><div id="chart" style="width:100%;height:100vh;"></div>
<script>Plotly.newPlot("chart", {json.dumps(traces)}, {json.dumps(layout)}, {{responsive:true}});</script></body></html>"""
            out_path = Path(out_html)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(html, encoding="utf-8")
        return {"traces": traces, "layout": layout}

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.78, 0.22],
        subplot_titles=(title, "Wilder ATR(14) [$]"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df_window.index,
            open=df_window["open"],
            high=df_window["high"],
            low=df_window["low"],
            close=df_window["close"],
            name="XAU/USD H4",
            increasing_line_color="#10B981",
            decreasing_line_color="#EF4444",
        ),
        row=1,
        col=1,
    )

    if swings_df is not None and not swings_df.empty:
        sh = swings_df[swings_df["swing_type"] == "resistance"]
        sl = swings_df[swings_df["swing_type"] == "support"]
        if not sh.empty:
            fig.add_trace(
                go.Scatter(
                    x=sh["swing_ts"],
                    y=sh["wick_extreme"],
                    mode="markers",
                    name="Swing High",
                    marker=dict(symbol="triangle-down", size=8, color="#F87171"),
                ),
                row=1,
                col=1,
            )
        if not sl.empty:
            fig.add_trace(
                go.Scatter(
                    x=sl["swing_ts"],
                    y=sl["wick_extreme"],
                    mode="markers",
                    name="Swing Low",
                    marker=dict(symbol="triangle-up", size=8, color="#34D399"),
                ),
                row=1,
                col=1,
            )

    x_end = df_window.index[-1]
    status_alpha = {"active": 0.22, "weakened": 0.14, "broken": 0.09, "invalidated": 0.05}
    status_dash = {"active": "solid", "weakened": "dash", "broken": "dot", "invalidated": "dot"}

    for _, z in zones_df.iterrows():
        is_res = z["zone_type"] == "resistance"
        alpha = status_alpha.get(z["status"], 0.15)
        fill = f"rgba(239, 68, 68, {alpha})" if is_res else f"rgba(16, 185, 129, {alpha})"
        line_col = "rgba(248, 113, 113, 0.75)" if is_res else "rgba(52, 211, 153, 0.75)"
        x0 = z["first_detected"] if pd.notna(z["first_detected"]) else df_window.index[0]

        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x_end,
            y0=z["zone_low"],
            y1=z["zone_high"],
            fillcolor=fill,
            line=dict(color=line_col, width=1.2, dash=status_dash.get(z["status"], "solid")),
            row=1,
            col=1,
        )
        label = (
            f"{z['zone_id']} [{z['status'].upper()}] "
            f"${z['zone_low']:.1f}-${z['zone_high']:.1f} | "
            f"Score {z['zone_score']:.0f} | Visits {int(z['interaction_count'])} | "
            f"Rej {z['rejection_strength']:.2f} ATR"
        )
        fig.add_annotation(
            x=x_end,
            y=z["midpoint"],
            text=label,
            showarrow=False,
            xanchor="right",
            font=dict(size=10, color="#F8FAFC"),
            bgcolor="rgba(12, 16, 27, 0.78)",
            bordercolor=line_col,
            borderwidth=1,
            row=1,
            col=1,
        )

    if "atr_14" in df_window.columns:
        fig.add_trace(
            go.Scatter(
                x=df_window.index,
                y=df_window["atr_14"],
                mode="lines",
                name="ATR(14)",
                line=dict(color="#38BDF8", width=1.5),
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#090D16",
        plot_bgcolor="#0C101B",
        height=780,
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=20, t=55, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )

    if out_html is not None:
        out_path = Path(out_html)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(out_path))
    return fig


def apply_polarity_flip(zdf: pd.DataFrame, current_close: float) -> pd.DataFrame:
    """Role-reversal (polarity flip): broken support below price becomes active resistance,
    and broken resistance above price becomes active support.
    """
    if zdf is None or zdf.empty or not np.isfinite(current_close):
        return zdf
    out = zdf.copy()
    for idx, row in out.iterrows():
        if str(row["status"]) != "broken":
            continue
        zt = str(row["zone_type"])
        zlo, zhi = float(row["zone_low"]), float(row["zone_high"])
        if zt == "support" and current_close < zlo:
            out.at[idx, "status"] = "active"
            out.at[idx, "zone_type"] = "resistance"
            out.at[idx, "first_detected"] = f"{row['first_detected']}_flip"
        elif zt == "resistance" and current_close > zhi:
            out.at[idx, "status"] = "active"
            out.at[idx, "zone_type"] = "support"
            out.at[idx, "first_detected"] = f"{row['first_detected']}_flip"
    return out


def detect_z3_zones(df: pd.DataFrame, lookback: int = 300) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audited Z3 Zone Engine: 2-swing, 4L/4R, 0.50x ATR clustering, 300-bar recency + Polarity Flip."""
    cfg = ZoneConfig(
        swing_left=4,
        swing_right=4,
        min_swings_per_zone=2,
        cluster_eps_atr=0.50,
        max_cluster_width_atr=1.00,
        lookback_bars=min(lookback, len(df) - 1),
    )
    zdf, sw, win = detect_h4_zones_at(df, as_of_idx=len(df) - 1, cfg=cfg)
    zdf_flipped = apply_polarity_flip(zdf, float(df["close"].iloc[-1]))
    return zdf_flipped, sw, win
