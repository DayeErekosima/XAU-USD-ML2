"""Data-quality and cross-source validation checks for Phase 1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG
from src.data.cleaning import resample_mid


def session_of(ts: pd.DatetimeIndex) -> np.ndarray:
    h = ts.hour
    return np.select(
        [(h >= 21) & (h < 23), (h >= 23) | (h < 7), (h >= 7) & (h < 12), (h >= 12) & (h < 16)],
        ["Rollover 21-23", "Asia 23-07", "London 07-12", "LDN/NY 12-16"],
        default="NY PM 16-21",
    )


def gap_report(df: pd.DataFrame, tf_minutes: int, top: int = 8) -> dict:
    """Intra-week gaps: consecutive bars further apart than one interval, excluding spans touching Saturday."""
    idx = df.index
    step = pd.Series(idx[1:] - idx[:-1], index=idx[1:])
    mask = (step > pd.Timedelta(minutes=tf_minutes)).values
    gap_end = idx[1:][mask]
    gap_start = idx[:-1][mask]
    gap_len = gap_end - gap_start
    # Weekend: starts Thu/Fri and ends Sun/Mon (Mon covers holiday-extended weekends), lasting >= 36h.
    weekend = (gap_start.dayofweek >= 3) & np.isin(gap_end.dayofweek, [6, 0]) & (gap_len >= pd.Timedelta(hours=36))
    # Known FX holiday closures: Christmas / New Year
    md_start = gap_start.month * 100 + gap_start.day
    holiday = np.isin(md_start, [1224, 1225, 1231, 101]) & ~weekend
    intra_mask = ~(weekend | holiday)
    intra_len = pd.Series(gap_len[intra_mask], index=gap_end[intra_mask])
    big = intra_len[intra_len >= pd.Timedelta(hours=1)].sort_values(ascending=False)
    return {
        "gaps_total": int(mask.sum()),
        "weekend_gaps": int(weekend.sum()),
        "holiday_gaps": int(holiday.sum()),
        "intraweek_gaps": int(intra_mask.sum()),
        "intraweek_gaps_ge_1h": int(len(big)),
        "largest_intraweek": [f"{t - g} -> {t} ({g})" for t, g in big.head(top).items()],
    }


def quality_report(df: pd.DataFrame, tf: str) -> dict:
    tfm = CFG.tf_minutes[tf]
    rep = {
        "tf": tf,
        "rows": int(len(df)),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "tz": str(df.index.tz),
        "monotonic_unique": bool(df.index.is_monotonic_increasing and df.index.is_unique),
        "saturday_bars": int((df.index.dayofweek == 5).sum()),
        "flat_bars": int(df["is_flat"].sum()),
        "zero_volume_bars": int((df["volume"] == 0).sum()),
        "negative_spread_bars": int((df["spread_c_pips"] < 0).sum()),
        "spread_pips": {
            "median": round(float(df["spread_c_pips"].median()), 2),
            "mean": round(float(df["spread_c_pips"].mean()), 2),
            "p95": round(float(df["spread_c_pips"].quantile(0.95)), 2),
            "p99": round(float(df["spread_c_pips"].quantile(0.99)), 2),
            "max": round(float(df["spread_c_pips"].max()), 2),
        },
    }
    rep.update(gap_report(df, tfm))
    sess = pd.Series(session_of(df.index), index=df.index)
    rep["spread_by_session_median"] = {
        k: round(float(v), 2) for k, v in df["spread_c_pips"].groupby(sess).median().items()
    }
    rep["spread_by_year_median"] = {
        int(k): round(float(v), 2) for k, v in df["spread_c_pips"].groupby(df.index.year).median().items()
    }
    rep["bar_range_pips_median"] = round(float(((df["mid_h"] - df["mid_l"]) / CFG.pip_size).median()), 2)
    return rep


def resample_consistency(lower: pd.DataFrame, higher: pd.DataFrame, minutes: int, tol_pips: float = 0.15) -> dict:
    """Compare higher-TF OANDA candles against candles rebuilt from the lower TF."""
    rebuilt = resample_mid(lower, minutes)
    j = higher[["mid_o", "mid_h", "mid_l", "mid_c"]].join(rebuilt, rsuffix="_rb", how="inner")
    out = {"compared_bars": int(len(j)), "higher_only": int(len(higher.index.difference(rebuilt.index)))}
    for c in ("o", "h", "l", "c"):
        diff = (j[f"mid_{c}"] - j[f"mid_{c}_rb"]).abs() / CFG.pip_size
        out[f"{c}_match_pct"] = round(float((diff <= tol_pips).mean() * 100), 3)
        out[f"{c}_p99_diff_pips"] = round(float(diff.quantile(0.99)), 3)
    return out


def cross_source_report(oanda_m1: pd.DataFrame, duka_m1: pd.DataFrame) -> dict:
    """OANDA vs Dukascopy M1 comparison: price agreement, return correlation, spread comparison."""
    d = duka_m1.copy()
    for s in ("o", "h", "l", "c"):
        d[f"mid_{s}"] = (d[f"bid_{s}"] + d[f"ask_{s}"]) / 2.0
    d["spread_c_pips"] = (d["ask_c"] - d["bid_c"]) / CFG.pip_size
    j = oanda_m1[["mid_c", "spread_c_pips"]].join(d[["mid_c", "spread_c_pips"]], lsuffix="_oa", rsuffix="_dk", how="inner")
    if j.empty:
        return {"overlap_bars": 0}
    diff = (j["mid_c_oa"] - j["mid_c_dk"]).abs() / CFG.pip_size
    r_oa = j["mid_c_oa"].diff()
    r_dk = j["mid_c_dk"].diff()
    return {
        "overlap_bars": int(len(j)),
        "overlap_start": str(j.index[0]),
        "overlap_end": str(j.index[-1]),
        "close_diff_pips_median": round(float(diff.median()), 3),
        "close_diff_pips_p95": round(float(diff.quantile(0.95)), 3),
        "close_diff_pips_p99": round(float(diff.quantile(0.99)), 3),
        "within_0.5_pip_pct": round(float((diff <= 0.5).mean() * 100), 2),
        "return_corr_1m": round(float(r_oa.corr(r_dk)), 4),
        "spread_median_oanda": round(float(j["spread_c_pips_oa"].median()), 2),
        "spread_median_dukascopy": round(float(j["spread_c_pips_dk"].median()), 2),
        "spread_p95_oanda": round(float(j["spread_c_pips_oa"].quantile(0.95)), 2),
        "spread_p95_dukascopy": round(float(j["spread_c_pips_dk"].quantile(0.95)), 2),
    }
