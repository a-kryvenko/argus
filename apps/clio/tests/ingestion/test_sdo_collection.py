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
    return load_observation_config().observations['aia_171_nrt'].model_copy(update={'freshness_minutes': 60})


async def collect(policy, now, mode='live'):
    return (await collector.collect(policy, channel='171', source='aia.nrt_171', mode=mode, now=now))


@pytest.mark.anyio
async def test_live_collection_is_idempotent(storage, scientific_source, policy):
    first = await collect(policy, scientific_source.now)
    assert first.received == 1 and not first.failed
    before = dict(storage.objects)
    assert (await collect(policy, scientific_source.now)).retained == 1
    assert before == storage.objects and scientific_source.download.call_count == 1


@pytest.mark.anyio
async def test_duplicate_lane_is_skipped(storage, policy, scientific_source):
    async with ingestion_lock(730200):
        assert (await collect(policy, scientific_source.now)).status == 'busy'


@pytest.mark.anyio
async def test_backfill_uses_policy_window_and_channel(storage, policy, scientific_source, monkeypatch):
    policy = policy.model_copy(update={'retention_days': 2, 'backfill_days': 1})
    def pretend_download(candidate, path):
        path.write_bytes(b'validated original')
        return FileContent(candidate.slot)

    download = AsyncMock(side_effect=pretend_download)
    monkeypatch.setattr(collector, 'download', download)
    report = (await collector.collect(policy, channel='1600', source='aia.nrt_1600', mode='backfill', now=scientific_source.now))
    assert report.received == 24
    assert {call.args[0].payload[0] for call in download.call_args_list} == {'1600'}
    assert all(call.args[0].slot >= scientific_source.now-timedelta(days=1) for call in download.call_args_list)


@pytest.mark.anyio
async def test_404_does_not_publish_objects(storage, scientific_source):
    response = requests.Response()
    response.status_code = 404
    scientific_source.download.side_effect = requests.HTTPError(response=response)
    assert (await collector.collect_one(scientific_source.slot, '171', clock=lambda: scientific_source.now, source='aia.nrt_171')) == 'missing'
    assert not storage.objects


@pytest.mark.anyio
async def test_unknown_channel_is_rejected_before_download(scientific_source):
    assert (await collector.collect_one(scientific_source.slot, 'other', clock=lambda: scientific_source.now, source='aia.nrt_171')) == 'missing'
    scientific_source.download.assert_not_called()


def test_sdo_configuration_uses_independent_product_policies():
    from clio.config import ClioObservations, load_observation_config
    from pydantic import ValidationError
    config = load_observation_config()
    policy = config.observations['aia_171_nrt'].model_dump()
    policy.update(retention_days=45, backfill_days=45)
    assert ClioObservations(observations={'aia_171_nrt': policy}).observations['aia_171_nrt'].retention_days == 45
    with pytest.raises(ValidationError, match='backfill exceeds retention'):
        ClioObservations(observations={'aia_171_nrt': {**policy, 'retention_days': 4}})
    with pytest.raises(ValidationError, match='incompatible'):
        ClioObservations(observations={'aia_171_nrt': {**policy, 'backfill_days': 0, 'sources': {'live': ['nasa.aia_browse'], 'historical': []}}})
    with pytest.raises(ValidationError):
        ClioObservations(observations={}, sdo_images={'enabled': True})
