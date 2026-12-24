"""Record links to originals that scouts missed; hourly normalization downloads them."""
import asyncio
from datetime import datetime, timedelta

import requests
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from clio.config import ClioObservations
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.db.session import get_db_session
from clio.files import gong, sdo
from clio.observationcatalog import FILE_METRICS
from clio.products import OBSERVATIONS
from clio.report import Failure, JobReport, JobStatus
from clio.slots import floor_slot, slots

RAW_NAMES = {observation: metric for metric, observation in FILE_METRICS.items()}
HOUR = timedelta(hours=1)


async def backfill_files(config: ClioObservations, *, now: datetime) -> JobReport:
    end = floor_slot(now, 60)
    failures = []
    files = {}
    for observation, policy in config.observations.items():
        if OBSERVATIONS[observation].kind != 'file':
            continue
        metric = RAW_NAMES[observation]
        # Each file observation has exactly one archive.
        [source] = policy.sources.historical
        hours = slots(end - timedelta(days=policy.backfill_days), end, policy.resolution_minutes)
        missing, known = await _load_gaps(metric, hours)
        links, error = {}, None
        if missing:
            links, error = await asyncio.to_thread(
                _find_links, OBSERVATIONS[observation].channel, missing, {url for _, url in known})
            await _save_links(metric, source, links, received_at=now)
        covered = {floor_slot(at, 60) for at in (*(at for at, _ in known), *links)}
        files[observation] = {'linked': len(links), 'unavailable': len(set(missing) - covered)}
        if error:
            failures.append(Failure(observation, error))
    incomplete = failures or any(counts['unavailable'] for counts in files.values())
    return JobReport(JobStatus.PARTIAL if incomplete else JobStatus.COMPLETE, failures, details={'files': files})


async def _load_gaps(metric: str, hours: list[datetime]) -> tuple[list[datetime], list[tuple[datetime, str]]]:
    """Return hours without a stored original and the links already recorded for the period."""
    if not hours:
        return [], []
    start, end = hours[0], hours[-1] + HOUR
    async with get_db_session() as session:
        stored = set(await session.scalars(select(Observation.observed_at).where(
            Observation.metric == metric, Observation.observed_at >= start, Observation.observed_at < end)))
        links = await session.execute(select(RawObservation.observed_at, RawObservation.value).where(
            RawObservation.metric == metric, RawObservation.observed_at >= start, RawObservation.observed_at < end))
        known = [(at, url) for at, url in links]
    return [hour for hour in hours if hour not in stored], known


def _find_links(
    channel: str | None, hours: list[datetime], known: set[str],
) -> tuple[dict[datetime, str], str | None]:
    """Return newly found links and the last source error."""
    return _sdo_links(channel, hours, known) if channel else _gong_links(hours, known)


def _sdo_links(channel: str, hours: list[datetime], known: set[str]) -> tuple[dict[datetime, str], str | None]:
    links, error = {}, None
    for hour in reversed(hours):
        url = sdo.observation_url(channel, hour)
        if url in known:
            continue
        try:
            response = requests.head(url, timeout=10, allow_redirects=True)
            if response.status_code == 404:
                continue
            response.raise_for_status()
        except requests.RequestException as exc:
            error = str(exc)
            if exc.response is None:
                # Every other hour would wait for the same unreachable host.
                break
            continue
        links[hour] = url
    return links, error


def _gong_links(hours: list[datetime], known: set[str]) -> tuple[dict[datetime, str], str | None]:
    try:
        archived = gong.candidates(hours[0], hours[-1] + HOUR)
    except requests.RequestException as exc:
        return {}, str(exc)
    return {at: url for at, url in archived.items() if floor_slot(at, 60) in hours and url not in known}, None


async def _save_links(metric: str, source: str, links: dict[datetime, str], *, received_at: datetime) -> None:
    if not links:
        return
    rows = [{'observed_at': at, 'received_at': received_at, 'metric': metric, 'source': source,
             'value': url, 'quality': 'good'} for at, url in links.items()]
    async with get_db_session() as session, session.begin():
        await session.execute(insert(RawObservation).values(rows).on_conflict_do_nothing())
