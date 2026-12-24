from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from clio.config import ClioObservations, load_observation_config
from clio.ingestion.collect_files import collect_observation
from clio.ingestion.extras import sdo
from clio.ingestion.file_batch import FileReport
from clio.ingestion.utils.file_observations import save

NOW = datetime(2026, 11, 2, 10, 30, tzinfo=UTC)


@pytest.mark.anyio
async def test_missing_scientific_observation_time_is_rejected(storage, tmp_path):
    path = tmp_path / 'original.fits'
    path.write_bytes(b'original')
    with pytest.raises(ValueError, match='Observation time'):
        await save(path, observation='sdo.aia.171.nrt', observed_at=None, source_product='aia.nrt_171')


@pytest.mark.anyio
async def test_backfill_uses_the_configured_channel_and_source(monkeypatch):
    config = load_observation_config()
    collect = AsyncMock(return_value=FileReport())
    monkeypatch.setattr(sdo, 'collect', collect)
    report = await collect_observation(config, 'aia_171_nrt', now=NOW)
    assert report.status == 'complete'
    collect.assert_awaited_once_with(
        config.observations['aia_171_nrt'], channel='171', source='aia.nrt_171', now=NOW,
    )


def test_nrt_products_can_be_configured_per_channel():
    policy = load_observation_config().observations['aia_171_nrt'].model_dump()
    policy['sources'] = {'live': [], 'historical': ['aia.nrt_94']}
    config = ClioObservations(observations={'aia_094_nrt': policy})
    assert list(config.observations) == ['aia_094_nrt']
