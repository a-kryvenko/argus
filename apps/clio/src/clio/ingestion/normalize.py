"""Aggregate closed UTC hours from raw observations."""

import math
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from statistics import mean

from sqlalchemy import delete, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from clio.config import ClioObservations
from clio.db.locks import ingestion_lock
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.db.session import get_db_session
from clio.ingestion.hourly_files import FILE_METRICS, HOURLY_LOCK, hourly_file_ids
from clio.ingestion.report import JobReport, JobStatus
from clio.ingestion.utils.slots import floor_slot
from clio.observationcatalog import RAW_METRICS, source_rank

WIND_METRICS = frozenset(metric for metric in RAW_METRICS if metric.startswith("wind."))
WIND_BASIS = "wind.basis"


async def refresh_normalized_observations(
    config: ClioObservations, now: datetime | None = None,
) -> JobReport:
    now = now or datetime.now(UTC)
    end = floor_slot(now, 60)
    days = min(config.retention.live_days, config.retention.normalized_days)
    start = end - timedelta(days=days)
    async with ingestion_lock(HOURLY_LOCK) as acquired:
        if not acquired:
            return JobReport(JobStatus.BUSY)
        return await _refresh(start, end, now)


async def load_live_wind_hours(session: AsyncSession, since: datetime, until: datetime) -> set[datetime]:
    """Hours measured at L1, which archived near-Earth wind must not complete."""
    return set(await session.scalars(select(Observation.observed_at).where(
        Observation.metric == WIND_BASIS, Observation.value == "l1",
        Observation.observed_at >= since, Observation.observed_at < until,
    )))


async def _refresh(start: datetime, end: datetime, now: datetime) -> JobReport:
    raw = RawObservation
    # Raw storage keeps good and bad versions separately. Only the latest
    # receipt for each source and instant determines eligibility.
    query = (
        select(raw.observed_at, raw.metric, raw.source, raw.value, raw.quality,
               func.bool_or(raw.quality == "good").over(
                   partition_by=(raw.observed_at, raw.metric, raw.source)).label("was_good"))
        .where(raw.observed_at >= start, raw.observed_at < end, raw.received_at <= now)
        .distinct(raw.observed_at, raw.metric, raw.source)
        .order_by(raw.observed_at, raw.metric, raw.source, raw.received_at.desc(), raw.id.desc())
    )
    # Stored values that live samples may have produced. Others come from archives and stay.
    replaceable = set()
    sampled_wind_hours = set()
    numbers = defaultdict(lambda: defaultdict(list))
    files = defaultdict(list)
    async with get_db_session() as session:
        for row in await session.execute(query):
            key = floor_slot(row.observed_at, 60), row.metric
            if row.metric in WIND_METRICS:
                sampled_wind_hours.add(key[0])
            elif row.was_good:
                replaceable.add(key)
            if row.quality != "good":
                continue
            if row.metric in FILE_METRICS:
                files[key].append(row)
                continue
            try:
                value = float(row.value)
            except ValueError:
                continue
            if math.isfinite(value):
                numbers[key][row.source].append(value)

    # Competing feeds differ in cadence and calibration, so an hour uses only one.
    values = {
        key: str(mean(sources[min(sources, key=lambda source: source_rank(key[1], source))]))
        for key, sources in numbers.items()
    }
    # Live wind is measured at L1. It replaces a whole archived hour, because
    # near-Earth values are time-shifted and cannot be mixed with it.
    wind_hours = {hour for hour, metric in values if metric in WIND_METRICS}
    values.update({(hour, WIND_BASIS): "l1" for hour in wind_hours})
    file_ids, failures = await hourly_file_ids(files, now)
    values.update(file_ids)
    records = [
        {"observed_at": hour, "metric": metric, "value": value}
        for (hour, metric), value in values.items()
    ]
    async with get_db_session() as session, session.begin():
        # A stored L1 hour is revoked when its live samples are no longer usable.
        wind_hours |= sampled_wind_hours & await load_live_wind_hours(session, start, end)
        replaceable.update((hour, metric) for hour in wind_hours for metric in (*WIND_METRICS, WIND_BASIS))
        # Keep a published original during transient download failures.
        invalid = list(replaceable - values.keys() - files.keys())
        if invalid:
            await session.execute(delete(Observation).where(
                tuple_(Observation.observed_at, Observation.metric).in_(invalid)
            ))
        for offset in range(0, len(records), 1000):
            stmt = insert(Observation).values(records[offset:offset + 1000])
            await session.execute(stmt.on_conflict_do_update(
                constraint="uq_observations_hour_metric",
                set_={"value": stmt.excluded.value},
                where=Observation.value != stmt.excluded.value,
            ))
    return JobReport(
        JobStatus.PARTIAL if failures or not records else JobStatus.COMPLETE,
        failures=failures,
        details={"processed_hours": len({hour for hour, _ in values})},
    )
