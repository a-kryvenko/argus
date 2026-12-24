"""Fill hourly GOES means from NOAA's science archive."""

import asyncio
import os
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from clio.backfill.providers import goes_history
from clio.db.models.observation import Observation
from clio.db.session import get_db_session
from clio.ingestion.file_batch import SOURCE_ERRORS
from clio.ingestion.report import Failure, JobReport, JobStatus
from clio.ingestion.utils.slots import floor_slot, slots
from clio.observationcatalog import HOURLY_MODEL_METRICS, RAW_METRICS

RAW_NAMES = {series["id"]: raw for raw, series in RAW_METRICS.items() if series["id"] in HOURLY_MODEL_METRICS}
BACKGROUND = "goes_xray_background"


async def backfill_goes(days: int, *, now: datetime) -> JobReport:
    end = floor_slot(now, 1440)
    start = end - timedelta(days=days)
    async with get_db_session() as session:
        stored = await session.scalars(select(Observation.observed_at).where(
            Observation.metric == RAW_NAMES["goes_mgii_index"],
            Observation.observed_at >= start, Observation.observed_at < end,
        ))
        hours = Counter(floor_slot(at, 1440) for at in stored)
    incomplete = [day for day in slots(start, end, 1440) if hours[day] < 24]
    if not incomplete:
        return JobReport(details={"goes_hours": 0})

    try:
        rows = await asyncio.to_thread(lambda: list(hourly_rows(pd.DatetimeIndex(incomplete))))
    except SOURCE_ERRORS as exc:
        return JobReport(JobStatus.PARTIAL, [Failure("goes", str(exc))])

    async with get_db_session() as session, session.begin():
        for offset in range(0, len(rows), 1000):
            await session.execute(insert(Observation).values(rows[offset:offset + 1000]).on_conflict_do_nothing())
    return JobReport(details={"goes_hours": len({row["observed_at"] for row in rows})})


def hourly_rows(days: pd.DatetimeIndex) -> Iterator[dict]:
    for frame in _archive_frames(days):
        spectrum = [name for name in RAW_NAMES if name != BACKGROUND]
        hourly = frame.groupby(frame.timestamp.dt.floor("h"))[spectrum].mean()
        # The background is a daily value stamped with the start of its own day.
        background = (frame.dropna(subset=[BACKGROUND])
                      .drop_duplicates("goes_xray_background_timestamp")
                      .set_index("goes_xray_background_timestamp")[[BACKGROUND]])
        for values in (hourly, background):
            for (at, name), value in values.stack().dropna().items():
                yield {"observed_at": at.to_pydatetime(), "metric": RAW_NAMES[name], "value": str(value)}


def _archive_frames(days: pd.DatetimeIndex) -> Iterator[pd.DataFrame]:
    satellites = [int(value) for value in os.getenv("GOES_ARCHIVE_SATELLITES", "18,16").split(",")]
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "clio" / "goes-archive"
    goes_history.prune_archive_cache(cache)
    with goes_history.archive_session() as session:
        files = goes_history.discover_goes_history(sorted(set(days.year)), satellites, session)
        yield from goes_history.iter_goes_history(
            files, days, satellites, cache, session,
            refresh=True, refresh_after=goes_history.REVALIDATE_SECONDS,
        )
