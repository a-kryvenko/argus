from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from clio.cleanup import cleanup_files
from clio.config import load_observation_config
from clio.db.locks import ingestion_lock
from clio.db.models.observation import Observation
from clio.files.storage import save
from clio.normalization.hourly_files import HOURLY_LOCK
from sqlalchemy import insert

from tests.support.clio import find_files as find

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)


async def stored(observation, at, *, content=b'original', details=None):
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / 'original.fits'
        path.write_bytes(content)
        return await save(path, observation=observation, observed_at=at, source_product='source', details=details)


@pytest.mark.anyio
async def test_files_expire_after_their_hours_and_unknown_observations_are_preserved(storage):
    config = load_observation_config()
    metric = 'sdo.aia.171.nrt'
    expired = NOW - timedelta(days=config.retention.normalized_days, seconds=1)
    await stored(metric, NOW - timedelta(days=config.retention.normalized_days))
    referenced = await stored(metric, expired)
    await stored(metric, expired, content=b'unreferenced')
    for retired in ('goes', 'aia_193_browse', 'unknown'):
        await stored(retired, expired)
    with storage.engine.begin() as connection:
        connection.execute(insert(Observation).values(
            observed_at=NOW, metric=metric, value=str(referenced['file_id'])))
    report = await cleanup_files(config, NOW)
    assert report == {'expired': 3, 'files_deleted': 3, 'failed': 0}
    assert len(await find(metric)) == 2
    assert len(await find('unknown')) == 1
    assert len(storage.objects) == 3


@pytest.mark.anyio
async def test_partial_delete_hides_incomplete_file_and_retries(storage, monkeypatch):
    config = load_observation_config()
    # Files stored before variants were retired still list them.
    row = await stored('gong.zqs', NOW-timedelta(days=90), details={'extra_files': ['512.webp']})
    storage.objects[row['bucket'], '512.webp'] = (b'variant', NOW, 'image/webp')
    delete = storage.client.delete_object.side_effect

    def fail_original(**kwargs):
        if kwargs['Key'] == row['key']:
            raise OSError('S3 unavailable')
        return delete(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage.client, 'delete_object', Mock(side_effect=fail_original))
        assert (await cleanup_files(config, NOW))['failed'] == 1
    assert not (await find('gong.zqs')) and len(storage.objects) == 1
    assert (await cleanup_files(config, NOW))['expired'] == 1
    assert not (await find('gong.zqs')) and not storage.objects


@pytest.mark.anyio
async def test_cleanup_obeys_collection_lock_and_batch_limit(storage):
    config = load_observation_config()
    for day in (90, 91):
        (await stored('gong.zqs', NOW-timedelta(days=day)))
    async with ingestion_lock(HOURLY_LOCK):
        assert (await cleanup_files(config, NOW))['busy']
    assert (await cleanup_files(config, NOW, max_files=1))['expired'] == 1
    assert len(await find('gong.zqs')) == 1


@pytest.mark.anyio
async def test_replaying_identical_original_reuses_receipt(storage):
    first = (await stored('gong', NOW))
    replay = (await stored('gong', NOW))
    assert replay['id'] == first['id']
    assert replay['file']['timestamp'] == first['file']['timestamp']
    assert len(await find('gong')) == len(storage.objects) == 1


@pytest.mark.anyio
async def test_original_requires_an_unambiguous_observation_time(tmp_path):
    with pytest.raises(ValueError, match='Observation time'):
        await save(tmp_path / 'original.fits', observation='gong', observed_at=NOW.replace(tzinfo=None),
                   source_product='gong.archive')


@pytest.mark.anyio
async def test_retry_publishes_file_independently_of_metadata(storage, monkeypatch, tmp_path):
    path = tmp_path / 'original.fits'
    path.write_bytes(b'original')
    metadata = {'file_state': 'deleting'}
    options = {'observation': 'gong', 'observed_at': NOW, 'source_product': 'gong.archive', 'details': metadata}

    with monkeypatch.context() as patch:
        patch.setattr(storage.client, 'put_object', Mock(side_effect=OSError('S3 unavailable')))
        with pytest.raises(OSError, match='S3 unavailable'):
            (await save(path, **options))
    assert (await find('gong')) == []

    published = (await save(path, **options))
    assert published['details'] == metadata
    assert [row['id'] for row in (await find('gong'))] == [published['id']]
