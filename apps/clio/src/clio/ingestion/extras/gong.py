"""Discover and validate original GONG magnetograms."""
import asyncio
from datetime import UTC, timedelta

from clio.ingestion.file_batch import (
    Candidate,
    FileContent,
    FileReport,
    collect_file_slots,
    publish_candidate,
)
from clio.ingestion.report import JobStatus
from clio.ingestion.utils.file_observations import find
from clio.ingestion.utils.slots import floor_slot, slots


def candidates(start, end, *, historical, pending, resolution):
    from clio.providers import gong as provider

    if historical:
        step = timedelta(minutes=resolution)
        days = sorted({day for slot in pending
                       for day in slots(floor_slot(slot, 1440), min(slot + step, end), 1440)})
        frames = [provider.candidates(max(start, day), min(end, day+timedelta(days=1)), historical=True)
                  for day in days]
    else:
        frames = [provider.candidates(start, end, historical=False)]
    return [Candidate(floor_slot(observed, resolution), (observed, url))
            for frame in frames for observed, url in frame.itertuples(index=False, name=None)]


async def download(candidate, path):
    return await asyncio.to_thread(_download, candidate, path)


def _download(candidate, path):
    from clio.providers import gong as provider

    observed, url = candidate.payload
    content = provider.download(url)
    recorded_at = provider.validate_magnetogram(content, observed)
    path.write_bytes(content)
    return FileContent(recorded_at, {'source_url': url})


async def snapshot_values(observed, url, source):
    return await publish_candidate(Candidate(floor_slot(observed, 60), (observed, url)), observation='gong',
                             source=source, extension='.fits', download=download)


async def collect(policy, *, source, mode, now) -> FileReport:
    if now.tzinfo is None:
        raise ValueError('now must include a timezone')
    if mode not in ('live', 'backfill'):
        raise ValueError('Use live or backfill')
    now = now.astimezone(UTC)
    historical = mode == 'backfill'
    end = floor_slot(now, 60) if historical else now
    window = timedelta(days=policy.backfill_days) if historical else timedelta(minutes=policy.freshness_minutes)
    start = end - window
    if not start < end:
        raise ValueError('Choose a positive GONG window')
    resolution = policy.resolution_minutes if historical else policy.live_resolution_minutes
    interval_start = start if historical else floor_slot(start, resolution)
    interval_end = end if historical else end + timedelta(microseconds=1)

    result = await collect_file_slots(
        observation='gong', source=source, historical=historical,
        required=slots(interval_start, interval_end, resolution),
        find_retained=lambda: find('gong', start=start, end=end+timedelta(microseconds=1)),
        slot_for=lambda observed: floor_slot(observed, resolution),
        candidates=lambda pending: candidates(start, end, historical=historical, pending=pending, resolution=resolution),
        download=download, extension='.fits',
    )
    if not historical and result.status != JobStatus.BUSY:
        expected = max(1, int(window.total_seconds() // (resolution * 60)))
        result.missing = max(0, expected-len(result.receipts))
        complete = not result.errors and result.latest is not None and result.latest >= start
        result.status = JobStatus.COMPLETE if complete else JobStatus.PARTIAL
    return result.summary(source)
