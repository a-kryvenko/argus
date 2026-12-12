"""Download validated scientific originals to tmp, upload and store their references."""
import asyncio
import logging
from datetime import UTC, datetime, timedelta

import requests
from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy.exc import SQLAlchemyError

from clio.ingestion.file_batch import (
    Candidate,
    FileContent,
    FileReport,
    collect_file_slots,
    publish_candidate,
)
from clio.ingestion.report import JobStatus
from clio.ingestion.utils.file_observations import find
from clio.ingestion.utils.products import FILE_OBSERVATIONS
from clio.ingestion.utils.slots import floor_slot, slots

logger = logging.getLogger(__name__)


def utc(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError('Expected timezone-aware timestamp')
    return value.astimezone(UTC)


def observation_slots(now, *, days, resolution_minutes):
    current = utc(now)
    interval = slots(current - timedelta(days=days), current + timedelta(microseconds=1), resolution_minutes)
    return list(reversed(interval))


MATCH_TOLERANCE = timedelta(minutes=2)


async def download(candidate, path):
    return await asyncio.to_thread(_download, candidate, path)


def _download(candidate, path):
    from clio.providers import sdo as provider

    channel, clock = candidate.payload
    url = provider.observation_url(channel, candidate.slot)
    try:
        provider.download_file(url, path)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise
    _, metadata = provider.read_native_fits(path, channel, slot=candidate.slot, now=clock())
    return FileContent(utc(metadata['observed_at']), {'source_url': url, 'channel': channel})


async def collect_one(slot, channel, *, clock, source):
    observation = FILE_OBSERVATIONS.get(('sdo', channel))
    if observation is None:
        return 'missing'
    try:
        if await find(observation, start=slot-MATCH_TOLERANCE, end=slot+MATCH_TOLERANCE+timedelta(seconds=1)):
            return 'retained'
        result = await publish_candidate(Candidate(slot, (channel, clock)), observation=observation,
                                   source=source, extension='.fits', download=download)
    except (OSError, ValueError, BotoCoreError, ClientError, SQLAlchemyError) as exc:
        logger.warning('SDO observation failed: %s %s: %s', slot, channel, exc)
        return 'failed'
    return 'received' if result is not None else 'missing'


async def collect(policy, *, channel, source, mode, now) -> FileReport:
    observation = FILE_OBSERVATIONS['sdo', channel]
    historical = mode == 'backfill'
    resolution = policy.resolution_minutes if historical else policy.live_resolution_minutes
    horizon = timedelta(days=policy.backfill_days) if historical else timedelta(minutes=policy.freshness_minutes)
    interval = [slot for slot in observation_slots(now, days=policy.retention_days, resolution_minutes=resolution)
                if slot >= now - horizon]

    def slot_for(stamp):
        return floor_slot(stamp + MATCH_TOLERANCE, resolution)

    async def retained():
        if not interval:
            return []
        rows = await find(observation, start=interval[-1]-MATCH_TOLERANCE,
                    end=interval[0]+MATCH_TOLERANCE+timedelta(seconds=1))
        return [row for row in rows
                if abs(slot_for(row['observed_at']) - row['observed_at']) <= MATCH_TOLERANCE]

    def candidates(pending):
        return [Candidate(slot, (channel, lambda: datetime.now(UTC))) for slot in interval if slot in pending]

    result = await collect_file_slots(
        observation=observation, source=source, historical=historical, required=interval,
        find_retained=retained, slot_for=slot_for, candidates=candidates, download=download, extension='.fits', workers=4,
    )
    if not historical and result.status != JobStatus.BUSY and not result.errors:
        result.status = JobStatus.COMPLETE
    return result.summary(source)
