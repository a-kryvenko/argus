"""PostgreSQL catalogs read saved references without downloading objects."""
from datetime import UTC, datetime, timedelta

import pytest


@pytest.mark.anyio
@pytest.mark.parametrize('metric, observation', [('gong.zqs', 'gong'), ('sdo.aia.171.nrt', 'aia_171_nrt')])
async def test_file_catalog_reads_metadata_without_object_downloads(file_api, file_database, tmp_path, metric, observation):
    from clio.db.models.observation import Observation
    from clio.ingestion.utils.file_observations import save
    from sqlalchemy import insert

    observed_at = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    path = tmp_path / 'original.fits'
    path.write_bytes(b'original')
    saved = await save(path, observation=metric, observed_at=observed_at, source_product='archive')
    with file_database.begin() as connection:
        connection.execute(insert(Observation).values(
            observed_at=observed_at, metric=metric, value=str(saved['file_id'])))

    def catalog(start):
        response = file_api.get('/internal/v1/files', params={
            'observation': observation, 'start': start.isoformat(), 'end': (start+timedelta(hours=1)).isoformat(),
        })
        assert response.status_code == 200, response.text
        return response.json()['data']

    [file] = catalog(observed_at)
    assert file['observation'] == observation and file['file']['bucket'] == 'argus-private'
    assert catalog(observed_at+timedelta(hours=1)) == []
