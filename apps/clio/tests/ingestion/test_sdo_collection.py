from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
import requests
from clio.db.locks import ingestion_lock
from clio.ingestion.extras import sdo as collector
from clio.ingestion.file_batch import FileContent


@pytest.fixture
def policy():
    from clio.config import load_observation_config
    return load_observation_config().observations['aia_171_nrt'].model_copy(update={'backfill_days': 1})


@pytest.mark.anyio
async def test_duplicate_lane_is_skipped(storage, policy, scientific_source):
    async with ingestion_lock(730201):
        report = await collector.collect(policy, channel='171', source='aia.nrt_171', now=scientific_source.now)
        assert report.status == 'busy'


@pytest.mark.anyio
async def test_backfill_uses_policy_window_and_channel(storage, policy, scientific_source, monkeypatch):
    def pretend_download(candidate, path):
        path.write_bytes(b'validated original')
        return FileContent(candidate.slot)

    download = AsyncMock(side_effect=pretend_download)
    monkeypatch.setattr(collector, 'download', download)
    report = (await collector.collect(policy, channel='1600', source='aia.nrt_1600', now=scientific_source.now))
    assert report.received == 24
    assert {call.args[0].payload[0] for call in download.call_args_list} == {'1600'}
    assert all(call.args[0].slot >= scientific_source.now-timedelta(days=1) for call in download.call_args_list)


@pytest.mark.anyio
async def test_404_does_not_publish_objects(storage, scientific_source, policy):
    response = requests.Response()
    response.status_code = 404
    scientific_source.download.side_effect = requests.HTTPError(response=response)
    report = await collector.collect(policy, channel='171', source='aia.nrt_171', now=scientific_source.now)
    assert report.missing and not report.failed
    assert not storage.objects


def test_sdo_configuration_uses_independent_product_policies():
    from clio.config import ClioObservations, load_observation_config
    from pydantic import ValidationError
    config = load_observation_config()
    policy = config.observations['aia_171_nrt'].model_dump()
    policy['backfill_days'] = 45
    assert ClioObservations(observations={'aia_171_nrt': policy}).observations['aia_171_nrt'].backfill_days == 45
    with pytest.raises(ValidationError, match='incompatible'):
        ClioObservations(observations={'aia_171_nrt': {**policy, 'sources': {'live': [], 'historical': ['gong.archive']}}})
    with pytest.raises(ValidationError):
        ClioObservations(observations={}, sdo_images={'enabled': True})
