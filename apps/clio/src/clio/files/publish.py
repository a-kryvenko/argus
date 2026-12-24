"""Download one FITS original, validate it and store it as an immutable file."""

import asyncio
import zlib
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy.exc import SQLAlchemyError

from clio.files import gong, sdo
from clio.files.storage import save
from clio.observationcatalog import FILE_METRICS
from clio.products import OBSERVATIONS

# Truncated and corrupt gzip originals raise EOFError and zlib.error, not OSError.
SOURCE_ERRORS = (OSError, EOFError, zlib.error, RuntimeError, ValueError, BotoCoreError, ClientError, SQLAlchemyError)

GONG_METRIC = 'gong.zqs'


async def publish_original(metric: str, url: str, observed_at: datetime, *, source: str, now: datetime) -> str:
    """Return the identifier of the stored file."""
    with TemporaryDirectory(prefix='clio-original-') as temporary:
        path = Path(temporary) / 'original.fits'
        recorded_at = await asyncio.to_thread(_download, metric, url, observed_at, now, path)
        stored = await save(path, observation=metric, source_product=source,
                            observed_at=recorded_at, details={'source_url': url})
    return str(stored['file_id'])


def _download(metric: str, url: str, observed_at: datetime, now: datetime, path: Path) -> datetime:
    """Write a validated original and return the observation time from its header."""
    if metric == GONG_METRIC:
        if not url.startswith((gong.LIVE_URL, gong.ARCHIVE_URL)) or gong.observation_time(url) != observed_at:
            raise ValueError('Unexpected GONG URL')
        content = gong.download(url)
        recorded_at = gong.validate_magnetogram(content, observed_at)
        path.write_bytes(content)
        return recorded_at

    channel = OBSERVATIONS[FILE_METRICS[metric]].channel
    if url != sdo.observation_url(channel, observed_at):
        raise ValueError('Unexpected SDO URL')
    sdo.download_file(url, path)
    return sdo.validate_native_fits(path, channel, slot=observed_at, now=now)
