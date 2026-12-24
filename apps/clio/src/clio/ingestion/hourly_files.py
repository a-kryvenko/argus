"""Select the earliest valid FITS original in each UTC hour."""

from datetime import datetime

from sqlalchemy import select

from clio.db.models.file_observation import FileObservation, FileState
from clio.db.session import get_db_session
from clio.ingestion.extras import gong, sdo
from clio.ingestion.file_batch import SOURCE_ERRORS, Candidate, publish_candidate
from clio.ingestion.report import Failure
from clio.observationcatalog import FILE_METRICS

HOURLY_LOCK = 730240


async def _file_id(row, hour: datetime, now: datetime, retained: dict) -> str | None:
    if row.metric == "gong.zqs":
        from clio.backfill.providers.gong import LIVE_URL, observation_time

        if not row.value.startswith(LIVE_URL) or observation_time(row.value) != row.observed_at:
            raise ValueError("Unexpected GONG URL")
        candidate = Candidate(hour, (row.observed_at, row.value))
        download = gong.download
    else:
        from clio.backfill.providers.sdo import observation_url

        channel = sdo.CHANNELS[row.metric]
        if row.value != observation_url(channel, hour):
            raise ValueError("Unexpected SDO URL")
        candidate = Candidate(hour, (channel, lambda: now))
        download = sdo.download
    existing = retained.get((row.metric, row.value))
    if existing:
        return existing
    result = await publish_candidate(
        candidate, observation=row.metric, source=row.source, extension=".fits", download=download,
    )
    return str(result["file_id"]) if result else None


async def hourly_file_ids(files: dict, now: datetime) -> tuple[dict, list[Failure]]:
    if not files:
        return {}, []
    # Published originals are immutable. Reuse them on replay, while still
    # considering earlier candidates discovered after the first run.
    async with get_db_session() as session:
        stored = await session.execute(select(
            FileObservation.observation, FileObservation.details["source_url"].as_string(),
            FileObservation.file_id,
        ).where(
            FileObservation.observation.in_(list(FILE_METRICS)), FileObservation.state == FileState.READY,
        ))
        retained = {(metric, url): str(file_id) for metric, url, file_id in stored}

    values = {}
    failures = []
    for key, candidates in files.items():
        hour, metric = key
        error = "File unavailable"
        for row in candidates:
            try:
                file_id = await _file_id(row, hour, now, retained)
            except SOURCE_ERRORS as exc:
                error = str(exc)
                continue
            if file_id:
                values[key] = file_id
                break
        else:
            failures.append(Failure(metric, error, hour.isoformat()))
    return values, failures
