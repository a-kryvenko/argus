"""Discover and validate original GONG magnetograms."""
import asyncio
from datetime import timedelta

from clio.ingestion.file_batch import (
    Candidate,
    FileContent,
    FileReport,
    collect_file_slots,
)
from clio.ingestion.utils.file_observations import find
from clio.ingestion.utils.slots import floor_slot, slots


def candidates(start, end, *, pending, resolution):
    from clio.backfill.providers import gong as provider

    step = timedelta(minutes=resolution)
    days = sorted({day for slot in pending
                   for day in slots(floor_slot(slot, 1440), min(slot + step, end), 1440)})
    frames = [provider.candidates(max(start, day), min(end, day+timedelta(days=1))) for day in days]
    return [Candidate(floor_slot(observed, resolution), (observed, url))
            for frame in frames for observed, url in frame.itertuples(index=False, name=None)]


async def download(candidate, path):
    return await asyncio.to_thread(_download, candidate, path)


def _download(candidate, path):
    from clio.backfill.providers import gong as provider

    observed, url = candidate.payload
    content = provider.download(url)
    recorded_at = provider.validate_magnetogram(content, observed)
    path.write_bytes(content)
    return FileContent(recorded_at, {'source_url': url})


async def collect(policy, *, source, now) -> FileReport:
    end = floor_slot(now, 60)
    start = end - timedelta(days=policy.backfill_days)
    resolution = policy.resolution_minutes
    result = await collect_file_slots(
        observation='gong.zqs', source=source, required=slots(start, end, resolution),
        find_retained=lambda: find('gong.zqs', start=start, end=end),
        slot_for=lambda observed: floor_slot(observed, resolution),
        candidates=lambda pending: candidates(start, end, pending=pending, resolution=resolution),
        download=download, extension='.fits',
    )
    return result.summary(source)
