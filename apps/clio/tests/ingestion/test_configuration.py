from datetime import UTC, datetime
from itertools import pairwise
from unittest.mock import AsyncMock

import pytest
from clio.config import ClioObservations, load_observation_config
from clio.ingestion.extras import sdo
from clio.ingestion.file_batch import FileContent
from clio.ingestion.utils.products import DONKI_LOCK, PRODUCTS, file_lock
from pydantic import ValidationError


def policy(metric):
    return load_observation_config().observations[metric].model_dump()


@pytest.mark.parametrize('mode', ['live', 'historical'])
def test_numeric_observations_allow_one_mode(mode):
    settings = policy('v')
    settings['sources']['historical' if mode == 'live' else 'live'] = []
    if mode == 'live':
        settings['backfill_days'] = 0
    config = ClioObservations(observations={'v': settings})
    assert getattr(config.observations['v'].sources, mode)


@pytest.mark.parametrize('field', ['resolution_minutes', 'backfill_days'])
def test_required_policy_settings_have_no_implicit_defaults(field):
    settings = policy('v')
    settings.pop(field)
    with pytest.raises(ValidationError, match=field):
        ClioObservations(observations={'v': settings})


def test_files_cannot_expire_separately_from_their_hours():
    settings = policy('gong')
    settings['retention_days'] = 2
    with pytest.raises(ValidationError, match='files expire with normalized observations'):
        ClioObservations(observations={'gong': settings})


def test_numeric_retention_must_cover_the_live_window():
    settings = policy('xrs_a')
    settings.update(backfill_days=2, retention_days=4)
    with pytest.raises(ValidationError, match='retention_days must cover the 6-day numeric window'):
        ClioObservations(observations={'xrs_a': settings})


def test_product_registry_covers_configured_sources_with_unique_locks():
    lanes = {product.lane for product in PRODUCTS.values() if product.lane is not None}
    locks = [DONKI_LOCK, *(lane.lock for lane in lanes)]
    assert len(set(locks)) == len(locks)
    for metric, settings in load_observation_config().observations.items():
        for mode in ('live', 'historical'):
            for source in getattr(settings.sources, mode):
                assert metric in PRODUCTS[source].metrics
                assert mode in PRODUCTS[source].modes
    assert file_lock('gong.archive') != file_lock('aia.nrt_171')
    assert 'gong.live' not in PRODUCTS
    assert PRODUCTS['aia.nrt_171'].modes == {'historical'}


@pytest.mark.parametrize('metric', ['gong', 'aia_171_nrt'])
def test_file_horizon_has_no_arbitrary_legacy_limit(metric):
    settings = policy(metric)
    settings['backfill_days'] = 180
    config = ClioObservations(observations={metric: settings})
    assert config.observations[metric].backfill_days == 180


@pytest.mark.anyio
async def test_nrt_sampling_uses_configured_interval(storage, monkeypatch):
    settings = policy('aia_171_nrt')
    settings.update(backfill_days=1, resolution_minutes=120)
    config = ClioObservations(observations={'aia_171_nrt': settings})
    def write(candidate, path):
        path.write_bytes(b'validated original')
        return FileContent(candidate.slot)

    collect = AsyncMock(side_effect=write)
    monkeypatch.setattr(sdo, 'download', collect)
    now = datetime(2026, 11, 2, 10, 30, tzinfo=UTC)
    report = (await sdo.collect(config.observations['aia_171_nrt'], channel='171',
        source='aia.nrt_171', now=now))
    assert report.received == 12
    slots = sorted((call.args[0].slot for call in collect.call_args_list), reverse=True)
    assert all((left-right).total_seconds() == 7200 for left, right in pairwise(slots))


def test_resolution_is_checked_against_source_capabilities():
    settings = policy('aia_171_nrt')
    settings['resolution_minutes'] = 30
    with pytest.raises(ValidationError, match='multiple of 60 minutes'):
        ClioObservations(observations={'aia_171_nrt': settings})
