"""Download validated scientific originals to tmp, upload and store their references."""
import asyncio
from datetime import UTC, datetime, timedelta

import requests

from clio.ingestion.file_batch import (
    Candidate,
    FileContent,
    FileReport,
    collect_file_slots,
)
from clio.ingestion.utils.file_observations import find
from clio.ingestion.utils.products import OBSERVATIONS
from clio.ingestion.utils.slots import floor_slot, slots
from clio.observationcatalog import FILE_METRICS

CHANNELS = {metric: OBSERVATIONS[name].channel for metric, name in FILE_METRICS.items() if OBSERVATIONS[name].channel}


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
    from clio.backfill.providers import sdo as provider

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


async def collect(policy, *, channel, source, now) -> FileReport:
    observation = next(metric for metric, name in CHANNELS.items() if name == channel)
    resolution = policy.resolution_minutes
    interval = observation_slots(now, days=policy.backfill_days, resolution_minutes=resolution)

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
        observation=observation, source=source, required=interval,
        find_retained=retained, slot_for=slot_for, candidates=candidates, download=download, extension='.fits', workers=4,
    )
    return result.summary(source)
