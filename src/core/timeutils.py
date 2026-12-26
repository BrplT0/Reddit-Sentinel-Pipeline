from datetime import UTC, datetime


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def utc_today_str() -> str:
    """Return the current UTC date formatted as YYYY-MM-DD."""
    return utc_now().strftime("%Y-%m-%d")


def from_unix_utc(timestamp: float | int) -> datetime:
    """Convert a Unix epoch timestamp into a timezone-aware UTC datetime."""
    return datetime.fromtimestamp(float(timestamp), tz=UTC)
