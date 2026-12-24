from datetime import timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from clio.backfill.providers import sdo as provider
from clio.config import ClioObservations
from clio.db.models.raw_observation import RawObservation
from clio.ingestion.normalize import refresh_normalized_observations
from clio.ingestion.utils.file_observations import find
from clio.ouroboros._storage import save_observations
from sqlalchemy.exc import SQLAlchemyError


async def normalize(source):
    await save_observations([RawObservation(
        observed_at=source.slot, received_at=source.now, metric="sdo.aia.171.nrt",
        source="sdo.aia.nrt", value=provider.observation_url("171", source.slot), quality="good",
    )])
    report = await refresh_normalized_observations(ClioObservations(observations={}), source.slot + timedelta(hours=1))
    return report.status


def capture_downloads(monkeypatch):
    download = provider.download_file
    paths = []
    def capture(url, path):
        paths.append(path)
        download(url, path)
    monkeypatch.setattr(provider, 'download_file', capture)
    return paths


@pytest.mark.anyio
async def test_download_upload_record_and_remove_tmp(storage, scientific_source, monkeypatch):
    paths = capture_downloads(monkeypatch)
    assert await normalize(scientific_source) == 'complete'
    row = (await find('sdo.aia.171.nrt'))[0]
    assert storage.objects['argus-private', row['key']][0] == scientific_source.content
    assert row['file_id'] == storage.files()[0]['id']
    assert len(storage.objects) == 1
    assert paths and all(not path.exists() and not path.parent.exists() for path in paths)
    assert await normalize(scientific_source) == 'complete'
    assert scientific_source.download.call_count == 1


@pytest.mark.anyio
async def test_interrupted_download_is_discarded(storage, scientific_source, monkeypatch):
    paths = []
    def fail(url, path):
        paths.append(path)
        path.write_bytes(b'incomplete FITS')
        raise OSError('download interrupted')
    monkeypatch.setattr(provider, 'download_file', fail)
    assert await normalize(scientific_source) == 'partial'
    assert not (await find('sdo.aia.171.nrt')) and not storage.objects
    assert all(not path.parent.exists() for path in paths)


@pytest.mark.parametrize('failure', ['upload', 'database'])
@pytest.mark.anyio
async def test_failed_storage_cleans_tmp_and_next_attempt_downloads_again(storage, scientific_source, monkeypatch, failure):
    paths = capture_downloads(monkeypatch)
    with monkeypatch.context() as patch:
        if failure == 'upload':
            patch.setattr(storage.client, 'put_object', Mock(side_effect=OSError('S3 unavailable')))
        else:
            patch.setattr('clio.ingestion.file_batch.save',
                          AsyncMock(side_effect=SQLAlchemyError('database unavailable')))
        assert await normalize(scientific_source) == 'partial'
    assert not (await find('sdo.aia.171.nrt')) and not storage.objects
    assert all(not path.parent.exists() for path in paths)
    assert await normalize(scientific_source) == 'complete'
    assert scientific_source.download.call_count == 2
    assert all(not path.parent.exists() for path in paths)
