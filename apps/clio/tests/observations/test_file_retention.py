from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from clio.config import load_observation_config
from clio.db.locks import ingestion_lock
from clio.ingestion.cleanup import cleanup_files
from clio.ingestion.utils.file_observations import find, save
from clio.ingestion.utils.products import file_lock

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)


async def stored(observation, at, *, content=b'original', variants=False):
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / 'original.fits'
        path.write_bytes(content)
        variant = path.with_name('512.webp')
        if variants:
            variant.write_bytes(b'variant')
        return (await save(path, observation=observation, observed_at=at, source_product='source',
                    variants=[variant] if variants else []))


@pytest.mark.anyio
async def test_retention_is_per_observation_and_unknown_observations_are_preserved(storage):
    config = load_observation_config()
    config.observations = {name: config.observations[name] for name in ('aia_171_nrt', 'aia_211_nrt')}
    config.observations['aia_171_nrt'].retention_days = 1
    config.observations['aia_211_nrt'].retention_days = 2
    (await stored('aia_171_nrt', NOW-timedelta(days=1)))
    (await stored('aia_171_nrt', NOW-timedelta(days=1, seconds=1)))
    (await stored('aia_211_nrt', NOW-timedelta(days=1, hours=1)))
    (await stored('unknown', NOW-timedelta(days=10)))
    report = (await cleanup_files(config, NOW))
    assert report['aia_171_nrt']['expired'] == 1
    assert report['aia_211_nrt']['expired'] == 0
    assert len(await find('aia_171_nrt')) == len(await find('unknown')) == 1
    assert len(storage.objects) == 3


@pytest.mark.anyio
async def test_partial_delete_hides_incomplete_file_and_retries(storage, monkeypatch):
    config = load_observation_config()
    config.observations = {'gong': config.observations['gong']}
    row = (await stored('gong', NOW-timedelta(days=90), variants=True))
    delete = storage.client.delete_object.side_effect

    def fail_original(**kwargs):
        if kwargs['Key'] == row['key']:
            raise OSError('S3 unavailable')
        return delete(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(storage.client, 'delete_object', Mock(side_effect=fail_original))
        assert (await cleanup_files(config, NOW))['gong']['failed'] == 1
    assert not (await find('gong')) and len(storage.objects) == 1
    assert (await cleanup_files(config, NOW))['gong']['expired'] == 1
    assert not (await find('gong')) and not storage.objects


@pytest.mark.anyio
async def test_cleanup_obeys_collection_lock_and_batch_limit(storage):
    config = load_observation_config()
    config.observations = {'gong': config.observations['gong']}
    for day in (90, 91):
        (await stored('gong', NOW-timedelta(days=day)))
    async with ingestion_lock(file_lock('gong.live')):
        assert (await cleanup_files(config, NOW))['gong']['busy']
    assert (await cleanup_files(config, NOW, max_files=1))['gong']['expired'] == 1
    assert len(await find('gong')) == 1


@pytest.mark.anyio
async def test_replaying_identical_original_reuses_receipt(storage):
    first = (await stored('gong', NOW))
    replay = (await stored('gong', NOW))
    assert replay['id'] == first['id']
    assert replay['file']['timestamp'] == first['file']['timestamp']
    assert len(await find('gong')) == len(storage.objects) == 1


@pytest.mark.anyio
async def test_retry_publishes_file_independently_of_metadata(storage, monkeypatch, tmp_path):
    path = tmp_path / 'original.fits'
    path.write_bytes(b'original')
    metadata = {'file_state': 'deleting'}
    options = {'observation': 'gong', 'observed_at': NOW, 'source_product': 'gong.live', 'details': metadata}

    with monkeypatch.context() as patch:
        patch.setattr(storage.client, 'put_object', Mock(side_effect=OSError('S3 unavailable')))
        with pytest.raises(OSError, match='S3 unavailable'):
            (await save(path, **options))
    assert (await find('gong')) == []

    published = (await save(path, **options))
    assert published['details'] == metadata
    assert [row['id'] for row in (await find('gong'))] == [published['id']]
