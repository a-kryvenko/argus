"""Owned copies of validated releases; no forecast or risk calculations."""
import gzip
import hashlib
import io
import json
import os
from uuid import UUID

import httpx
from intelligence_core.api import PRODUCTS, ForecastInput
from sqlalchemy import text

MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def fetch_release(product, *, release_id=None, known_release_id: UUID | None = None, transport=None) -> ForecastInput | None:
    if product not in PRODUCTS:
        raise ValueError('Unsupported product')
    url, token = os.getenv('FORECASTS_URL'), os.getenv('FORECASTS_SERVICE_TOKEN')
    if not url or not token:
        raise ValueError('FORECASTS_URL and FORECASTS_SERVICE_TOKEN are required')
    suffix = 'latest' if release_id is None else f'releases/{UUID(str(release_id))}'
    headers = {'Authorization': f'Bearer {token}'}
    if known_release_id is not None:
        headers['If-None-Match'] = f'"{known_release_id}"'
    endpoint = url.rstrip('/') + f'/internal/v1/forecasts/{product}/{suffix}'
    with (
        httpx.Client(timeout=httpx.Timeout(60, connect=10), trust_env=False, transport=transport) as client,
        client.stream('GET', endpoint, headers=headers) as response,
    ):
        if known_release_id is not None and response.status_code == 304:
            if response.headers.get('ETag') != headers['If-None-Match']:
                raise ValueError('Unexpected release validator')
            return None
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_bytes():
            content.extend(chunk)
            if len(content) > MAX_RESPONSE_BYTES:
                raise ValueError('Response too large')
    release = ForecastInput.model_validate_json(content)
    if release.product != product or (release_id is not None and str(release.release_id) != str(release_id)):
        raise ValueError('Unexpected release')
    return release


async def retain(session, run_id, inputs, *, captured_at):
    """Called within the assessment transaction. Deduplicate immutable releases."""
    for product, release in inputs.items():
        if release is None:
            continue
        if not isinstance(release, ForecastInput) or release.product != product:
            raise ValueError('Unexpected forecast input')
        content = json.dumps(release.model_dump(mode='json'), sort_keys=True,
                             separators=(',', ':'), ensure_ascii=False).encode('utf-8')
        if len(content) > MAX_RESPONSE_BYTES:
            raise ValueError('Forecast input too large')
        checksum = hashlib.sha256(content).hexdigest()
        stored = (await session.execute(text('''SELECT product,sha256 FROM forecast_input
            WHERE release_id=:release_id'''), {'release_id': release.release_id})).mappings().first()
        if stored is None:
            await session.execute(text('''INSERT INTO forecast_input
                (release_id,product,sha256,content_gzip,captured_at) VALUES (:release_id,:product,:sha256,:content_gzip,:captured_at)
                ON CONFLICT (release_id) DO NOTHING'''), {'release_id': release.release_id, 'product': product, 'sha256': checksum, 'content_gzip': gzip.compress(content, compresslevel=3, mtime=0), 'captured_at': captured_at})
            stored = (await session.execute(text('''SELECT product,sha256 FROM forecast_input
                WHERE release_id=:release_id'''), {'release_id': release.release_id})).mappings().first()
        if stored['product'] != product or stored['sha256'] != checksum:
            raise ValueError('Published release changed under the same ID')
        await session.execute(text('''INSERT INTO density_run_input(run_id,product,release_id)
            VALUES (:run_id,:product,:release_id)'''), {'run_id': run_id, 'product': product, 'release_id': release.release_id})


def decode(row):
    with gzip.GzipFile(fileobj=io.BytesIO(row['content_gzip'])) as stream:
        content = stream.read(MAX_RESPONSE_BYTES + 1)
    if len(content) > MAX_RESPONSE_BYTES or hashlib.sha256(content).hexdigest() != row['sha256']:
        raise ValueError('Retained forecast input is corrupt')
    release = ForecastInput.model_validate_json(content)
    if release.release_id != row['release_id'] or release.product != row['product']:
        raise ValueError('Unexpected retained forecast input')
    return release
