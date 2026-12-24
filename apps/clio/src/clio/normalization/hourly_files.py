"""Select the earliest valid FITS original in each UTC hour."""

from datetime import datetime

from sqlalchemy import select

from clio.db.models.file_observation import FileObservation, FileState
from clio.db.session import get_db_session
from clio.files.publish import SOURCE_ERRORS, publish_original
from clio.observationcatalog import FILE_METRICS
from clio.report import Failure

HOURLY_LOCK = 730240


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
        for row in candidates:
            try:
                values[key] = retained.get((metric, row.value)) or await publish_original(
                    metric, row.value, row.observed_at, source=row.source, now=now,
                )
                break
            except SOURCE_ERRORS as exc:
                error = str(exc)
        else:
            failures.append(Failure(metric, error, hour.isoformat()))
    return values, failures
