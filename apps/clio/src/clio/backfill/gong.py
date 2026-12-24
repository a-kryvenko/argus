"""Fill missing GONG magnetograms from the archive."""
from datetime import timedelta

from clio.backfill.file_batch import FileReport, collect_file_slots
from clio.files.downloads import download_gong
from clio.files.publish import Candidate
from clio.files.storage import find
from clio.slots import floor_slot, slots


def candidates(start, end, *, pending, resolution):
    from clio.files import gong as provider

    step = timedelta(minutes=resolution)
    days = sorted({day for slot in pending
                   for day in slots(floor_slot(slot, 1440), min(slot + step, end), 1440)})
    frames = [provider.candidates(max(start, day), min(end, day+timedelta(days=1))) for day in days]
    return [Candidate(floor_slot(observed, resolution), (observed, url))
            for frame in frames for observed, url in frame.itertuples(index=False, name=None)]


async def collect(policy, *, source, now) -> FileReport:
    end = floor_slot(now, 60)
    start = end - timedelta(days=policy.backfill_days)
    resolution = policy.resolution_minutes
    result = await collect_file_slots(
        observation='gong.zqs', source=source, required=slots(start, end, resolution),
        find_retained=lambda: find('gong.zqs', start=start, end=end),
        slot_for=lambda observed: floor_slot(observed, resolution),
        candidates=lambda pending: candidates(start, end, pending=pending, resolution=resolution),
        download=download_gong, extension='.fits',
    )
    return result.summary(source)
