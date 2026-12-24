import pytest
from clio.config import ClioObservations, load_observation_config
from clio.products import PRODUCTS
from pydantic import ValidationError


def policy(metric):
    return load_observation_config().observations[metric].model_dump()


@pytest.mark.parametrize('field', ['resolution_minutes', 'backfill_days'])
def test_required_policy_settings_have_no_implicit_defaults(field):
    settings = policy('v')
    settings.pop(field)
    with pytest.raises(ValidationError, match=field):
        ClioObservations(observations={'v': settings})


def test_product_registry_covers_configured_sources():
    for metric, settings in load_observation_config().observations.items():
        for source in settings.sources.historical:
            assert metric in PRODUCTS[source].metrics


@pytest.mark.parametrize('metric', ['gong', 'aia_171_nrt'])
def test_file_backfill_fits_the_lifetime_of_raw_links(metric):
    settings = {**policy(metric), 'backfill_days': 10}
    with pytest.raises(ValidationError, match='must not exceed retention.live_days'):
        ClioObservations(observations={metric: settings})
    config = ClioObservations(observations={metric: settings}, retention={'live_days': 10})
    assert config.observations[metric].backfill_days == 10


def test_each_sdo_channel_accepts_only_its_own_product():
    settings = {**policy('aia_171_nrt'), 'sources': {'historical': ['aia.nrt_94']}}
    assert ClioObservations(observations={'aia_094_nrt': settings}).observations['aia_094_nrt']
    with pytest.raises(ValidationError, match='incompatible or unknown historical product'):
        ClioObservations(observations={'aia_171_nrt': settings})


def test_resolution_is_checked_against_source_capabilities():
    settings = policy('aia_171_nrt')
    settings['resolution_minutes'] = 30
    with pytest.raises(ValidationError, match='multiple of 60 minutes'):
        ClioObservations(observations={'aia_171_nrt': settings})
