from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo

    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    """Return current Indian Standard Time (IST, UTC+05:30) as a naive datetime."""
    return datetime.now(IST_TZ).replace(tzinfo=None)


def today_ist() -> date:
    """Return today's date in Indian Standard Time (IST)."""
    return now_ist().date()


def to_ist(dt: datetime) -> datetime:
    """Convert an aware or naive-UTC datetime to naive IST."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST_TZ).replace(tzinfo=None)
