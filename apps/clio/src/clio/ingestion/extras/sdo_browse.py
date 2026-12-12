"""Prepare public AIA browse images and their responsive variants."""

import asyncio
import hashlib

from clio_contracts.sdo_browse import SIZES
from common.data.datamanager import bucket_name
from PIL import Image

from clio.ingestion.file_batch import (
    Candidate,
    FileContent,
    FileReport,
    collect_file_slots,
)
from clio.ingestion.report import JobStatus
from clio.ingestion.utils.file_observations import find


def _download(channel, path):
    from clio.providers.sdo import download_browse_file

    updated = download_browse_file(channel, path)
    with path.open('rb') as stream:
        return updated, hashlib.file_digest(stream, 'sha256').hexdigest()


def _variants(path):
    root = path.parent
    variants = []
    with Image.open(path) as image:
        if image.format != 'JPEG' or image.size != (4096, 4096):
            raise ValueError('Expected NASA 4096x4096 JPEG')
        original = image.convert('RGB')
        for size in SIZES:
            resized = original if size == 4096 else original.resize((size, size), Image.Resampling.LANCZOS)
            for format in ('jpg', 'webp'):
                if (size, format) == (4096, 'jpg'):
                    continue
                variant = root / f'{size}.{format}'
                resized.save(variant, format='JPEG' if format == 'jpg' else 'WEBP', quality=85 if size <= 512 else 90)
                variants.append(variant)
    return tuple(variants)


async def download(candidate, path):
    channel = candidate.payload
    now = candidate.slot
    updated, digest = await asyncio.to_thread(_download, channel, path)
    bucket = bucket_name('public')
    previous = await find(f'aia_{channel}_browse', bucket=bucket, limit=1)
    if previous and previous[0]['sha256'] == digest:
        return None
    variants = await asyncio.to_thread(_variants, path)
    published = updated if updated and updated.tzinfo and updated <= now else None
    received = (published or now).replace(second=0, microsecond=0)
    return FileContent(
        received, {'channel': channel, 'captured_at': None,
                   'asset_id': f'{received:%Y%m%d%H}_{channel}_{digest}',
                   'source_updated_at': published.isoformat() if published else None},
        bucket=bucket, variants=variants,
    )


async def collect(policy, *, channel, source, mode, now) -> FileReport:
    async def retained():
        return []

    result = await collect_file_slots(
        observation=f'aia_{channel}_browse', source=source, historical=False, required=[now],
        find_retained=retained, slot_for=lambda observed: observed,
        candidates=lambda pending: [Candidate(now, channel)], download=download, extension='.jpg',
    )
    if result.status == JobStatus.BUSY or result.errors:
        return result.summary(source)
    received = len(result.receipts)
    return FileReport(received=received, retained=1-received)
