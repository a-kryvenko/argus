from datetime import timedelta

from clio.ingestion.collect_numeric import _fetch_frames, select


async def fetch_and_select(metrics, policies, fetchers, now):
    start = now - timedelta(days=6)
    frames = await _fetch_frames(metrics, policies, fetchers, start, now)
    return select(frames, metrics, policies, start, now)
