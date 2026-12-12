import asyncio
from datetime import UTC, datetime, timedelta
from functools import partial
from unittest.mock import Mock, call

import pytest
from clio.config import load_observation_config
from clio.ingestion.utils.products import PRODUCTS
from clio.providers import goes_flux
from clio.providers._contract import archive_downloads

from apps.clio.tests.numeric_support import fetch_and_select

NOW = datetime(2026, 10, 27, 8, 30, tzinfo=UTC)


def record(energy, flux, at=NOW, **extra):
    return {'time_tag': at.isoformat(), 'satellite': 18, 'energy': energy, 'flux': flux, **extra}


def test_xrs_uses_corrected_flux_and_clips_to_native_valid_data():
    frame = goes_flux.parse_records('goes.xrs', [
        record('0.05-0.4nm', 2e-8, observed_flux=4e-8, electron_contaminaton=True),
        record('0.1-0.8nm', 3e-7),
        record('0.05-0.4nm', -99999., NOW - timedelta(minutes=2)),
        record('0.1-0.8nm', None, NOW - timedelta(minutes=1)),
        record('0.1-0.8nm', 1.e-6, NOW + timedelta(minutes=1)),
    ], NOW)
    good = frame.loc[frame.quality.isna()]
    assert good.set_index('metric').value.to_dict() == {'xrs_a': 2.e-8, 'xrs_b': 3.e-7}
    assert good.observed_at.eq(NOW).all() and good.spacecraft.eq('GOES-18').all()
    assert frame.quality.dropna().tolist() == ['flagged', 'missing']


@pytest.mark.parametrize(('product', 'satellite'), [('goes.protons', 18), ('goes.protons_secondary', 19)])
def test_proton_feeds_keep_only_10_and_100_mev_at_five_minute_slots(product, satellite):
    frame = goes_flux.parse_records(product, [
        record('>=10 MeV', .5, satellite=satellite), record('>=100 MeV', 0., satellite=satellite), record('>=50 MeV', .2),
        record('>=10 MeV', 3., NOW - timedelta(minutes=1)),
        record('>=100 MeV', float('inf'), NOW - timedelta(minutes=5)),
        record('>=10 MeV', True, NOW - timedelta(minutes=5)),
    ], NOW)
    good = frame.loc[frame.quality.isna()]
    assert good.set_index('metric').value.to_dict() == {'proton_10mev': .5, 'proton_100mev': 0.}
    assert good.observed_at.eq(NOW).all() and good.spacecraft.eq(f'GOES-{satellite}').all()
    assert frame.quality.dropna().tolist() == ['flagged', 'flagged']


@pytest.mark.parametrize(('product', 'feed', 'energy', 'metric'), [
    ('goes.xrs', 'xrays', '0.1-0.8nm', 'xrs_b'),
    ('goes.protons', 'integral-protons', '>=10 MeV', 'proton_10mev'),
])
def test_live_and_backfill_use_their_own_feed_windows(monkeypatch, product, feed, energy, metric):
    first = NOW - timedelta(days=4)
    monkeypatch.setattr(goes_flux, 'datetime', Mock(wraps=datetime, now=Mock(return_value=NOW)))
    response = Mock()
    response.json.return_value = [record(energy, 1., first), record(energy, 2.)]
    get = Mock(return_value=response)
    monkeypatch.setattr(goes_flux.requests, 'get', get)
    live = PRODUCTS[product].live(NOW - timedelta(hours=6), NOW + timedelta(microseconds=1))
    assert live[['metric', 'value']].to_dict('records') == [
        {'metric': metric, 'value': 2.},
    ]
    get.assert_called_once_with(f'{goes_flux.BASE_URL}/primary/{feed}-6-hour.json', timeout=(5, 25))

    get.reset_mock()
    with archive_downloads():
        assert PRODUCTS[product].historical(first, first + timedelta(days=1)).value.tolist() == [1.]
        assert PRODUCTS[product].historical(NOW, NOW + timedelta(minutes=1)).value.tolist() == [2.]
    get.assert_called_once_with(f'{goes_flux.BASE_URL}/primary/{feed}-7-day.json', timeout=(5, 25))


def test_secondary_protons_fill_missing_live_slots_in_both_bands(monkeypatch):
    metrics = ['proton_10mev', 'proton_100mev']
    policies = load_observation_config().observations
    assert all(policies[metric].sources.historical == ['goes.protons'] for metric in metrics)
    monkeypatch.setattr(goes_flux, 'datetime', Mock(wraps=datetime, now=Mock(return_value=NOW)))
    stale = NOW - timedelta(minutes=20)
    primary = [record('>=10 MeV', .5, stale), record('>=100 MeV', .1, stale)]
    secondary = [record('>=10 MeV', 2., stale), record('>=10 MeV', 1., satellite=19),
                 record('>=100 MeV', .2, satellite=19)]
    get = Mock(side_effect=[Mock(json=Mock(return_value=payload)) for payload in (primary, secondary)])
    monkeypatch.setattr(goes_flux.requests, 'get', get)
    async def fetch(product, start, end):
        return await asyncio.to_thread(product.live, start, end + timedelta(microseconds=1))

    fetchers = {name: partial(fetch, product) for name, product in PRODUCTS.items() if product.live}
    frame, report = asyncio.run(fetch_and_select(metrics, policies, fetchers, NOW))

    assert report.status == 'complete' and [failure.target for failure in report.failures] == []
    assert report.details['latest_observed_at'] == dict.fromkeys(metrics, NOW.isoformat())
    assert list(frame[['metric', 'value', 'source_product']].itertuples(index=False, name=None)) == [
        ('proton_10mev', .5, 'goes.protons'), ('proton_100mev', .1, 'goes.protons'),
        ('proton_10mev', 1., 'goes.protons_secondary'), ('proton_100mev', .2, 'goes.protons_secondary'),
    ]
    assert get.call_args_list == [
        call(f'{goes_flux.BASE_URL}/{role}/integral-protons-6-hour.json', timeout=(5, 25))
        for role in ('primary', 'secondary')
    ]
