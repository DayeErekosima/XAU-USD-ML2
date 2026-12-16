from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
UTC_TZ = timezone.utc

# Gold trades ~23h/day, 5 days/week (~252 trading days/yr)
BARS_PER_YEAR_15M = 252 * 92   # 23,184 15m bars/year
BARS_PER_YEAR_1H = 252 * 23    # 5,796 1h bars/year
BARS_PER_YEAR_4H = 252 * 6     # 1,512 4h bars/year
BARS_PER_YEAR_1D = 252


def is_market_open(ts_utc: datetime) -> bool:
    """DST-safe Gold (XAU/USD) trading hours: Sun 17:00 NY -> Fri 17:00 NY, daily break 17:00-18:00 NY Mon-Thu."""
    ny = ts_utc.astimezone(NY_TZ)
    wd = ny.weekday()  # Mon=0 .. Sun=6
    hour = ny.hour
    if wd == 5:  # Saturday
        return False
    if wd == 6:  # Sunday opens 17:00 NY
        return hour >= 17
    if wd == 4:  # Friday closes 17:00 NY
        return hour < 17
    # Mon-Thu: daily break 17:00-18:00 NY
    return hour != 17


def trading_day_open_utc(ts_utc: datetime) -> datetime:
    """Returns the UTC timestamp of the most recent 17:00 America/New_York session open <= ts_utc."""
    ny = ts_utc.astimezone(NY_TZ)
    session_open_ny = ny.replace(hour=17, minute=0, second=0, microsecond=0)
    if ny < session_open_ny:
        session_open_ny -= timedelta(days=1)
    return session_open_ny.astimezone(UTC_TZ)


def trading_session_label(ts_utc: datetime) -> str:
    """Identifies the primary NY-aligned trading date for session VWAP resets (18:00 NY open)."""
    ny = ts_utc.astimezone(NY_TZ)
    if ny.hour >= 18:
        d = (ny + timedelta(days=1)).date()
    else:
        d = ny.date()
    return d.isoformat()
