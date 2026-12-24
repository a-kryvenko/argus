"""Download handlers that validate GONG and SDO originals.

Source modules load on demand, because they need the numeric stack.
"""
import asyncio
from datetime import UTC, datetime

import requests

from clio.files.publish import FileContent
from clio.observationcatalog import FILE_METRICS
from clio.products import OBSERVATIONS

CHANNELS = {metric: OBSERVATIONS[name].channel for metric, name in FILE_METRICS.items() if OBSERVATIONS[name].channel}


def utc(value):
    value = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError('Expected timezone-aware timestamp')
    return value.astimezone(UTC)


async def download_gong(candidate, path):
    return await asyncio.to_thread(_download_gong, candidate, path)


def _download_gong(candidate, path):
    from clio.files import gong

    observed, url = candidate.payload
    content = gong.download(url)
    recorded_at = gong.validate_magnetogram(content, observed)
    path.write_bytes(content)
    return FileContent(recorded_at, {'source_url': url})


async def download_sdo(candidate, path):
    return await asyncio.to_thread(_download_sdo, candidate, path)


def _download_sdo(candidate, path):
    from clio.files import sdo

    channel, clock = candidate.payload
    url = sdo.observation_url(channel, candidate.slot)
    try:
        sdo.download_file(url, path)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            return None
        raise
    _, metadata = sdo.read_native_fits(path, channel, slot=candidate.slot, now=clock())
    return FileContent(utc(metadata['observed_at']), {'source_url': url, 'channel': channel})
