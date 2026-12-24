"""UTC-aligned observation slots."""

from datetime import UTC, datetime, timedelta

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def floor_slot(at: datetime, resolution_minutes: int) -> datetime:
    if at.utcoffset() is None or resolution_minutes <= 0:
        raise ValueError('Use timezone-aware bounds and a positive resolution')
    utc = at.astimezone(UTC)
    return utc - (utc - EPOCH) % timedelta(minutes=resolution_minutes)


def slots(start: datetime, end: datetime, resolution_minutes: int) -> list[datetime]:
    """Return epoch-aligned UTC instants in the half-open interval [start, end)."""
    if start.utcoffset() is None or end.utcoffset() is None or resolution_minutes <= 0:
        raise ValueError('Use timezone-aware bounds and a positive resolution')
    step = timedelta(minutes=resolution_minutes)
    slot = floor_slot(start, resolution_minutes)
    if slot < start:
        slot += step
    result = []
    while slot < end:
        result.append(slot)
        slot += step
    return result
