"""Strict Point-in-Time (PIT) Chronological Data Provider for EUR/USD.

Guarantees:
  - A candle is ONLY exposed at or after its actual close timestamp:
      * 15m bar opening at T is visible at T + 15m
      * 1H  bar opening at T is visible at T + 1h
      * 4H  bar opening at T is visible at T + 4h
      * 1D  bar opening at T is visible at T + 24h
  - Daily fundamental rows (already lagged +1 trading day) are sliced strictly <= current_time.
  - Modifying ANY candle or fundamental row strictly after `current_time` can NEVER alter
    any feature or prediction produced at `current_time`.
"""

from __future__ import annotations

import pandas as pd

from app.ml.swing_features import build_core_eurusd_dataset

TF_DURATION: dict[str, pd.Timedelta] = {
    "15min": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(hours=24),
}


class PointInTimeDataFeed:
    """Strict chronological market data store with zero future-candle access."""

    def __init__(
        self,
        *,
        df_1d: pd.DataFrame,
        df_4h: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_15m: pd.DataFrame | None,
        fundamentals: pd.DataFrame,
    ) -> None:
        self._raw = {
            "1d": df_1d.sort_index(),
            "4h": df_4h.sort_index(),
            "1h": df_1h.sort_index(),
        }
        if df_15m is not None:
            self._raw["15min"] = df_15m.sort_index()
        self._fund = fundamentals.sort_index()

    def get_completed_candles(self, tf: str, as_of: pd.Timestamp) -> pd.DataFrame:
        """Return ONLY candles whose close_time (open_time + tf_duration) <= as_of."""
        df = self._raw[tf]
        dur = TF_DURATION[tf]
        close_times = df.index + dur
        return df.loc[close_times <= as_of]

    def get_fundamentals_as_of(self, as_of: pd.Timestamp) -> pd.DataFrame:
        """Return ONLY fundamental records whose timestamp <= as_of."""
        return self._fund.loc[self._fund.index <= as_of]

    def build_observation_as_of(
        self,
        as_of: pd.Timestamp,
        feature_names: list[str],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Construct strictly causal daily feature matrix using ONLY data completed <= as_of."""
        d1_vis = self.get_completed_candles("1d", as_of)
        fund_vis = self.get_fundamentals_as_of(as_of)
        df_clean, X = build_core_eurusd_dataset(d1_vis, fund_vis)
        return df_clean, X[feature_names]

    def get_completed_ema_direction(self, tf: str, as_of: pd.Timestamp) -> str:
        """Return BULLISH / BEARISH / NEUTRAL from EMA20/50 using ONLY completed bars <= as_of."""
        vis = self.get_completed_candles(tf, as_of)
        if len(vis) < 55:
            return "NEUTRAL"
        c = vis["close"].astype(float)
        e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        return "BULLISH" if e20 >= e50 else "BEARISH"
