"""Archive source GOES samples without deriving solar indices."""
import asyncio
import logging
import os
from collections import defaultdict
from datetime import UTC, timedelta
from pathlib import Path

from clio.ingestion.file_batch import (
    Candidate,
    FileContent,
    FileReport,
    collect_file_slots,
)
from clio.ingestion.report import JobStatus
from clio.ingestion.utils.file_observations import find
from clio.ingestion.utils.slots import slots

logger = logging.getLogger(__name__)


def source_frames(start, end, historical, *, days=None):
    if not historical:
        from clio.providers.goes import fetch_goes
        yield fetch_goes(end=end, timeout=25)
        return
    import pandas as pd

    from clio.providers.goes_history import (
        REVALIDATE_SECONDS,
        archive_session,
        discover_goes_history,
        iter_goes_history,
        prune_archive_cache,
    )
    satellites = [int(value) for value in os.getenv('GOES_ARCHIVE_SATELLITES', '18,16').split(',')]
    days = days if days is not None else pd.date_range(start, end - timedelta(microseconds=1), freq='D')
    cache = Path(os.getenv('XDG_CACHE_HOME') or Path.home() / '.cache') / 'clio' / 'goes-archive'
    prune_archive_cache(cache)
    with archive_session() as session:
        files = discover_goes_history(sorted(set(days.year)), satellites, session)
        yield from iter_goes_history(files, days, satellites, cache, session,
                                     refresh=True, refresh_after=REVALIDATE_SECONDS)


def candidates(start, end, *, historical, resolution_minutes, pending):
    import pandas as pd

    resolution = f'{resolution_minutes}min'
    step = timedelta(minutes=resolution_minutes)
    options = {}
    if historical:
        days = {day for slot in pending for day in slots(slot, min(slot + step, end), 1440)}
        options['days'] = pd.DatetimeIndex(sorted(days))
    by_slot = defaultdict(list)
    for frame in source_frames(start, end, historical, **options):
        frame = frame.loc[frame.timestamp.le(end)]
        if historical:
            frame = frame.loc[frame.timestamp.ge(start) & frame.timestamp.lt(end)]
        groups = frame.groupby(frame.timestamp.dt.floor(resolution)) if historical else [(next(iter(pending)), frame)]
        for slot, samples in groups:
            if slot in pending and not samples.empty:
                by_slot[slot].append(samples)
    return [Candidate(slot, pd.concat(by_slot[slot], ignore_index=True)) for slot in sorted(by_slot)]


async def download(candidate, path):
    return await asyncio.to_thread(_download, candidate, path)


def _download(candidate, path):
    samples = candidate.payload
    samples.to_json(path, orient='records', date_format='iso')
    return FileContent(samples.timestamp.max().to_pydatetime())


async def download_snapshots(start, end, historical, expected=None, *, source, resolution_minutes):
    import pandas as pd

    resolution = f'{resolution_minutes}min'
    required = slots(start, end, resolution_minutes) if historical else [pd.Timestamp(end).floor(resolution)]

    async def retained():
        if expected is not None:
            return [record for (_, product), record in expected.items() if product == source]
        return await find('goes', start=start, end=end+timedelta(microseconds=1), source_product=source)

    return await collect_file_slots(
        observation='goes', source=source, historical=historical, required=required,
        find_retained=retained, slot_for=lambda stamp: pd.Timestamp(stamp).floor(resolution),
        candidates=lambda pending: candidates(start, end, historical=historical,
                                              resolution_minutes=resolution_minutes, pending=pending),
        download=download, extension='.json',
    )


async def collect(policy, *, source, mode, now) -> FileReport:
    if mode not in ('live', 'backfill') or now.tzinfo is None:
        raise ValueError('Use live/backfill and a timezone-aware time')
    now = now.astimezone(UTC)
    historical = mode == 'backfill'
    end = now.replace(hour=0, minute=0, second=0, microsecond=0) if historical else now
    start = end - timedelta(days=policy.backfill_days if historical else 1)
    if not start < end:
        raise ValueError('Choose a positive GOES backfill window')
    resolution = policy.resolution_minutes if historical else policy.live_resolution_minutes
    result = await download_snapshots(start, end, historical,
                                     source=source, resolution_minutes=resolution)
    if not historical and result.latest is not None and result.latest < now - timedelta(minutes=policy.freshness_minutes):
        result.missing = 1
        result.status = JobStatus.PARTIAL
    return result.summary(source)
