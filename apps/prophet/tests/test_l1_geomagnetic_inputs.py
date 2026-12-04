from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd
import pytest

from prophet.services.inputs.l1_geomagnetic import (
    WIND_PRODUCTS, prepare_l1_geomagnetic_indices, prepare_l1_wind_history,
    read_normalized_indices, read_operational_wind,
)


AS_OF = datetime(2026, 11, 26, 12, 0, 20, tzinfo=UTC)
HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)


def series(basis, seconds, points):
    return dict(time_basis=basis, resolution_seconds=seconds, aggregation='source', points=points)


def point(at, value, *, receipt=AS_OF, **details):
    return dict(observed_at=at.isoformat(), received_at=receipt.isoformat(), value=value, **details)


def test_operational_reader_requests_the_four_hour_minute_window():
    end = AS_OF.replace(second=0)
    oldest = end - 4 * HOUR
    values = dict(v=481.5, n=4.5, bx=-2, by=2, bz=-6, bt=7)
    data = {metric: series('measurement', 60, [
        point(oldest, values[metric], source_product=source, spacecraft='DSCOVR'),
        point(end, values[metric], source_product=source, spacecraft='DSCOVR'),
    ]) for metric, source in WIND_PRODUCTS.items()}
    data['v']['points'].insert(0, point(oldest, 720., source_product='omni.hourly', spacecraft='DSCOVR'))

    def respond(request):
        assert request.url.path == '/internal/v1/observations/operational'
        assert request.headers['authorization'] == 'Bearer test-token'
        assert dict(request.url.params) == {'metrics': ','.join(WIND_PRODUCTS), 'max_age_minutes': '241'}
        return httpx.Response(200, json={'success': True, 'data': data})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        wind = read_operational_wind(client, 'http://clio/', 'test-token', AS_OF)

    assert len(wind) == 240
    assert wind.index[0] == oldest and wind.index[-1] == end - MINUTE
    assert wind[list(WIND_PRODUCTS)].dropna().to_dict('index') == {oldest: values}


def test_normalized_index_reader_preserves_values_at_aligned_starts():
    end = AS_OF.replace(second=0)
    kp_stamp = end - 6 * HOUR
    dst_stamp = end - HOUR
    rows = [
        {'time': (end + 3 * HOUR).isoformat(), 'kp': 9, 'dst': -255},
        {'time': dst_stamp.isoformat(), 'kp': 7, 'dst': -12.5},
        {'time': kp_stamp.isoformat(), 'kp': 3.67, 'dst': 0, 'received_at': None},
        {'time': (kp_stamp - 3 * HOUR).isoformat(), 'kp': 2.33, 'dst': None},
        {'time': (kp_stamp - MINUTE).isoformat(), 'kp': 4, 'dst': -30},
    ]

    def respond(request):
        assert request.url.path == '/internal/v1/observations/history'
        assert request.headers['authorization'] == 'Bearer test-token'
        assert dict(request.url.params) == {
            'metrics': 'kp,dst', 'from': '2026-11-25T18:00:20Z', 'to': '2026-11-26T12:00:20Z',
        }
        return httpx.Response(200, json={'success': True, 'data': {'interval': '1h', 'points': rows}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        kp, dst = read_normalized_indices(client, 'http://clio/', 'test-token', AS_OF)

    assert list(kp.items()) == [(kp_stamp - 3 * HOUR, 2.33), (kp_stamp, 3.67)]
    assert list(dst.items()) == [(kp_stamp, 0), (dst_stamp, -12.5)]


def test_live_l1_solar_wind_uses_only_complete_causal_spacecraft_vectors():
    end = AS_OF.replace(second=0)
    usable = end - 2 * MINUTE
    late = end - MINUTE
    mixed = end - 3 * MINUTE
    archive = end - 4 * MINUTE
    flagged = end - 5 * MINUTE

    values = dict(v=481.5, n=4.5, bx=-2, by=2, bz=-6, bt=7)
    data = {}
    for metric, source in WIND_PRODUCTS.items():
        def sample(at, *, receipt=AS_OF, spacecraft='DSCOVR', product=source, quality=None):
            return point(at, values[metric], receipt=receipt, source_product=product,
                         spacecraft=spacecraft, quality=quality)
        data[metric] = series('measurement', 60, [
            sample(usable, receipt=AS_OF if metric == 'bz' else end),
            sample(late, receipt=AS_OF + MINUTE if metric == 'bz' else AS_OF),
            sample(mixed, spacecraft='ACE' if metric == 'v' else 'DSCOVR'),
            sample(archive, product='omni.hourly' if metric == 'bx' else source),
            sample(flagged, quality='flagged' if metric == 'n' else None),
            sample(end),
        ])
    wind = prepare_l1_wind_history(data, AS_OF)

    assert len(wind) == 240 and wind.index.max() == late
    complete = wind[[*WIND_PRODUCTS, 'received_at', 'spacecraft', 'plasma_speed', 'plasma_received_at']].dropna()
    assert list(complete.index) == [usable]
    assert complete.loc[usable].to_dict() == dict(v=481.5, n=4.5, bx=-2., by=2., bz=-6., bt=7.,
                                                 received_at=AS_OF, spacecraft='dscovr',
                                                 plasma_speed=481.5, plasma_received_at=end)
    assert wind.at[mixed, 'mag_bt'] == 7.
    assert wind.at[mixed, 'mag_bt_spacecraft'] == 'dscovr'
    assert wind.at[mixed, 'plasma_density'] == 4.5
    assert pd.isna(wind.at[late, 'mag_bz'])


def test_standalone_plasma_speed_keeps_its_own_receipt_clock():
    end = AS_OF.replace(second=0)
    earlier = end - 3 * MINUTE
    late = end - 2 * MINUTE
    archive = end - MINUTE
    receipt = end - MINUTE
    data = {metric: series('measurement', 60, []) for metric in WIND_PRODUCTS}
    data['v']['points'] = [
        point(earlier, 460., receipt=receipt, spacecraft='DSCOVR', source_product=WIND_PRODUCTS['v']),
        point(late, 420., receipt=AS_OF + MINUTE, spacecraft='DSCOVR', source_product=WIND_PRODUCTS['v']),
        point(archive, 410., spacecraft='DSCOVR', source_product='omni.hourly'),
        point(end, 515., spacecraft='DSCOVR', source_product=WIND_PRODUCTS['v']),
    ]
    wind = prepare_l1_wind_history(data, AS_OF)

    assert len(wind) == 240
    assert wind[list(WIND_PRODUCTS) + ['received_at', 'spacecraft']].isna().all(axis=None)
    assert wind.plasma_speed.dropna().to_dict() == {earlier: 460.}
    assert wind.plasma_received_at.dropna().to_dict() == {earlier: receipt}


def test_fast_geomagnetic_indices_use_native_clocks_and_both_receipt_delays():
    end = AS_OF.replace(second=0)
    kp_stamp = end - 6 * HOUR
    dst_stamp = end - 3 * HOUR

    data = {
        'kp': series('source_interval_start', 10800, [
            point(kp_stamp - 3 * HOUR, 4.67, receipt=AS_OF + MINUTE),
            point(kp_stamp, 3.67),
            point(kp_stamp + MINUTE, 5),
            point(kp_stamp + 3 * HOUR, 7),
        ]),
        'dst': series('source_interval_start', 3600, [
            point(dst_stamp - HOUR, -10.5, quality='flagged'),
            point(dst_stamp, -12.5),
            point(dst_stamp + MINUTE, -43),
            point(dst_stamp + HOUR, -54, receipt=AS_OF + MINUTE),
            point(dst_stamp + 2 * HOUR, -90),
        ]),
    }
    kp, dst = prepare_l1_geomagnetic_indices(data, AS_OF)

    assert kp.to_dict() == {kp_stamp: 3.67}
    assert dst.to_dict() == {dst_stamp: -12.5}


def test_missing_observations_return_the_regular_empty_wind_clock():
    data = {metric: series('measurement', 60, []) for metric in WIND_PRODUCTS}
    wind = prepare_l1_wind_history(data, AS_OF)
    assert len(wind) == 240
    assert wind.isna().all(axis=None)


def test_fast_wind_reader_rejects_incompatible_resolution():
    data = {metric: series('measurement', 3600, []) for metric in WIND_PRODUCTS}
    with pytest.raises(ValueError, match='Expected native Clio series'):
        prepare_l1_wind_history(data, AS_OF)
