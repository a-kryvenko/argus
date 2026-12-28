import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import httpx
import pandas as pd
import pytest
from forecast.calculation import ForecastResult
from forecast.inputs import ForecastInputs, ProswinPrediction
from forecast.observation import Observation, ObservationPoint
from prophet.services.inputs import loader as observations

NOW = datetime(2026, 9, 12, 12, tzinfo=UTC)


def stored_inputs():
    point = ObservationPoint(issue_time=NOW, bx=1, by=2, bz=-3, v=420, n=5,
                             t=100000, kp=2, dst=-10, ap=5, f10_7=120)
    return ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[point]))


def configure(monkeypatch, handler):
    monkeypatch.setenv('OBSERVATIONS_URL', 'http://observations')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'test-token')
    client = httpx.Client
    monkeypatch.setattr(httpx, 'Client', lambda **kwargs: client(
        transport=httpx.MockTransport(handler), **kwargs))


@pytest.fixture(autouse=True)
def read_sources_in_process(monkeypatch):
    def execute(target, *args, timeout_seconds, **kwargs):
        return target(*args, **kwargs)

    monkeypatch.setattr(observations, 'execute', execute)


def load_inputs(product='dst', cache=None):
    return asyncio.run(observations.load_product_inputs(
        product, NOW, {} if cache is None else cache, timeout_seconds=5,
    ))


def resource_response(request, payload):
    resource = request.url.path.removeprefix('/internal/v1/observations/')
    if resource == 'history':
        assert 'interval' not in request.url.params
        data = {'interval': payload.get('interval', '1h'), 'points': [
            dict(time=point['issue_time'], **{k: v for k, v in point.items() if k != 'issue_time'})
            for point in payload['observations']['points']]}
    else:
        raise AssertionError(resource)
    return httpx.Response(200, json={'success': True, 'data': data})


def test_reads_generic_resources_and_owns_history_windows(monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        assert request.headers['Authorization'] == 'Bearer test-token'
        payload = stored_inputs().model_dump(mode='json')
        if request.url.params.get('from') == f'{NOW-timedelta(days=29):%Y-%m-%dT%H:%M:%SZ}':
            payload['observations']['points'][0].update(
                issue_time=(NOW-timedelta(hours=1)).isoformat(), kp=3.67)
        return resource_response(request, payload)
    configure(monkeypatch, handler)
    shared = {}
    assert load_inputs(cache=shared).observations.points[0].v == 420
    assert len(calls) == 1
    assert all('as_of' not in request.url.params for request in calls)
    assert calls[0].url.params['from'] == f'{NOW-timedelta(days=60):%Y-%m-%dT%H:%M:%SZ}'
    assert calls[0].url.params['to'] == '2026-09-12T12:00:00.000001Z'
    assert calls[0].url.path.endswith('/history')
    assert calls[0].url.params['metrics'] == 'bx,by,bz,v,n,t,kp,dst,ap,f10_7'
    geomagnetic = load_inputs('geomagnetic-activity', shared)
    assert geomagnetic.geomagnetic_history.prior[0].kp == 3.67
    for product in ('solar-wind-density', 'hmf'):
        loaded = load_inputs(product, shared)
        assert loaded.solar_wind_hourly['series']['n']['points'] == [
            {'observed_at': (NOW-timedelta(hours=1)).isoformat(), 'value': 5.}]
        assert not loaded.proswin_predictions
    assert calls[1].url.path.endswith('/history')
    assert calls[1].url.params['from'] == f'{NOW-timedelta(days=29):%Y-%m-%dT%H:%M:%SZ}'
    assert calls[1].url.params['to'] == '2026-09-12T12:00:00Z'
    assert set(calls[1].url.params) == {'from', 'to', 'metrics'}
    assert calls[1].url.params['metrics'] == 'bx,by,bz,v,n,t,kp,dst,ap,f10_7'
    radiation = load_inputs('solar-radiation', shared)
    assert radiation.as_of == NOW
    assert calls[2].url.path.endswith('/history')
    assert set(calls[2].url.params['metrics'].split(',')) == {
        'goes_au_factor', 'goes_mgii_index', 'goes_xray_background', 'goes_lya_1216',
        *(f'goes_euv_{line}' for line in (256, 284, 304, 1175, 1335, 1405))}
    assert calls[2].url.params['from'] == '2026-08-07T00:00:00Z'
    assert calls[2].url.params['to'] == '2026-09-12T12:00:00Z'
    assert next(row.value for row in radiation.measurements if row.metric == 'f10_7') == 120
    assert len(calls) == 3


@pytest.mark.parametrize('prepared', [True, False])
def test_temperature_uses_proswin_speed_when_it_is_ready(monkeypatch, prepared):
    from prophet.services.proswin import cache, queue

    prediction = ProswinPrediction(valid_time=NOW + timedelta(hours=1), image_slot=NOW - timedelta(hours=95),
                                   available_at=NOW, value=500.)
    ready_at = NOW + timedelta(minutes=2)

    def prepare(inputs):
        assert inputs.speed_observations[0].v == 420
        if not prepared:
            raise OSError('queue is unavailable')
        return inputs.model_copy(update={'proswin_predictions': [prediction], 'proswin_ready_at': ready_at,
                                         'proswin_job': {'status': 'succeeded'}})

    monkeypatch.setattr(cache, 'read_predictions', lambda as_of: [])
    monkeypatch.setattr(queue, 'prepare', prepare)
    configure(monkeypatch, lambda request: resource_response(request, stored_inputs().model_dump(mode='json')))

    inputs = load_inputs('solar-wind-temperature')

    assert inputs.solar_wind_hourly['series']['t']['points'][0]['value'] == 100000
    assert inputs.proswin_predictions == ([prediction] if prepared else [])
    assert inputs.proswin_ready_at == (ready_at if prepared else None)


def test_speed_reads_the_latest_magnetic_map_and_the_previous_rotation(monkeypatch, tmp_path):
    from uuid import uuid4

    import numpy as np
    from astropy.io import fits
    from common.data import datamanager
    from prophet.services.proswin import cache, queue

    latitude = np.arange(180)[:, None] / 90 - 1
    header = fits.Header({'CRVAL1': 40., 'CRPIX1': 1., 'CDELT1': 1.})
    fits.writeto(tmp_path / 'map.fits', 10 * latitude * np.ones(360), header)
    keys = []

    def read_file(bucket, key, **_):
        keys.append(key)
        return (tmp_path / 'map.fits').read_bytes()

    def handler(request):
        if request.url.path != '/internal/v1/files':
            return resource_response(request, stored_inputs().model_dump(mode='json'))
        assert request.url.params['observation'] == 'gong'
        assert request.url.params['end'] == '2026-09-12T12:00:00Z'
        return httpx.Response(200, json={'success': True, 'data': [
            {'observation': 'gong', 'observed_at': (NOW - timedelta(hours=age)).isoformat(), 'sha256': 'a' * 64,
             'source_product': 'mrzqs', 'file': {'id': str(uuid4()), 'timestamp': NOW.isoformat(),
                                                 'bucket': 'argus-private', 'key': f'{age}h.fits'}}
            for age in (30, 3, 27)]})

    monkeypatch.setattr(datamanager, 'read_file', read_file)
    monkeypatch.setattr(cache, 'read_predictions', lambda as_of: [])
    monkeypatch.setattr(queue, 'prepare', lambda inputs: inputs)
    configure(monkeypatch, handler)

    inputs = load_inputs('solar-wind-speed')

    assert keys == ['3h.fits']
    assert inputs.coronal_track.observed_at == NOW - timedelta(hours=3)
    assert np.shape(inputs.coronal_track.values) == (4, 3, 144)
    assert inputs.solar_wind_hourly['series']['bx']['points'][0]['value'] == 1


def test_density_forecast_uses_stored_hours_without_minute_metadata(monkeypatch):
    import io
    from pathlib import Path

    import yaml
    from prophet.services.generation.calculation import (
        CalculationRequest,
        calculate_product,
    )

    configure(monkeypatch, lambda _: httpx.Response(200, json={'success': True, 'data': {
        'interval': '1h', 'points': [
            {'time': (NOW-timedelta(hours=2)).isoformat(), 'n': 45.0},
            {'time': (NOW-timedelta(hours=1)).isoformat(), 'n': 2.0, 'wind_time_basis': 'near_earth'},
        ]}}))
    inputs = load_inputs('solar-wind-density')
    workdir = Path(__file__).resolve().parents[3]
    registry = yaml.safe_load((workdir / 'configs/models_registry.yaml').read_text())['models']
    artifact, = calculate_product(CalculationRequest('solar-wind-density', inputs, workdir, registry))
    frame = pd.read_csv(io.BytesIO(artifact.content))
    assert artifact.model_info['input_time_basis'] == 'normalized'
    assert artifact.model_info['usable_hours'] == 2
    assert frame.lead_hours.tolist() == list(range(1, 121))
    assert frame.n_q50.tolist() == pytest.approx([2.0] * 120)
    assert frame.n_q10.between(0, frame.n_q50).all()
    assert frame.n_q90.ge(frame.n_q50).all()


def test_goes_failure_does_not_prevent_numeric_forecast(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        if 'goes_mgii_index' in request.url.params['metrics']:
            return httpx.Response(503)
        return resource_response(request, stored_inputs().model_dump(mode='json'))

    configure(monkeypatch, handler)
    cache = {}
    for product in ('solar-radiation', 'atmospheric-density'):
        with pytest.raises(RuntimeError, match='goes input unavailable'):
            load_inputs(product, cache)
    assert load_inputs('dst', cache).observations.points[0].v == 420
    assert ['goes_mgii_index' in request.url.params['metrics'] for request in calls] == [
        False, True, True]


@pytest.mark.parametrize('status', [401, 503])
def test_owner_failure_is_propagated_without_fallback(monkeypatch, status):
    configure(monkeypatch, lambda _: httpx.Response(status))
    with pytest.raises(RuntimeError, match='hourly input unavailable') as error:
        load_inputs()
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


def test_empty_inputs_fail_without_ingestion(monkeypatch):
    payload = stored_inputs().model_dump(mode='json')
    payload['observations']['points'] = []
    configure(monkeypatch, lambda request: resource_response(request, payload))
    with pytest.raises(RuntimeError, match='check ingestion'):
        load_inputs()


def test_rejects_incompatible_contract(monkeypatch):
    payload = stored_inputs().model_dump(mode='json')
    payload['interval'] = '5m'
    configure(monkeypatch, lambda request: resource_response(request, payload))
    with pytest.raises(RuntimeError, match='hourly input unavailable') as error:
        load_inputs()
    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.parametrize(('raw', 'expected'), [
    ({'kp': 2.67, 'dst': -4.5, 'ap': 5.5, 'f10_7': 150.5},
     {'kp': 3, 'dst': -5, 'ap': 6, 'f10_7': 151}),
    ({'kp': 2.33, 'dst': -4.4, 'ap': 5.4, 'f10_7': 112.75},
     {'kp': 2, 'dst': -4, 'ap': 5, 'f10_7': 113}),
])
def test_fractional_inputs_are_rounded_only_for_integer_model_fields(monkeypatch, raw, expected):
    payload = stored_inputs().model_dump(mode='json')
    payload['observations']['points'][0].update(raw)
    configure(monkeypatch, lambda request: resource_response(request, payload))
    result = load_inputs()
    assert result.observations.points[0].model_dump(include=set(expected)) == expected
    assert {row.metric: row.value for row in result.measurements} == {
        metric: raw[metric] for metric in ('dst', 'ap', 'f10_7')
    }


def test_verification_reads_normalized_hours_and_excludes_end(monkeypatch):
    from prophet.services.verification import read_targets
    times = pd.date_range('2026-01-01', periods=4, freq='h', tz='UTC')
    calls = []
    def handler(request):
        calls.append(request)
        assert request.url.path == '/internal/v1/observations/history'
        assert request.headers['Authorization'] == 'Bearer test-token'
        assert 'interval' not in request.url.params
        assert request.url.params['from'] == '2026-01-01T00:00:00Z'
        assert request.url.params['to'] == '2026-01-01T03:00:00Z'
        return httpx.Response(200, json={'success': True, 'data': {'interval': '1h', 'points': [
            {'time': time.isoformat(), 'v': 400., 'wind_time_basis': 'l1'} for time in times]}})
    configure(monkeypatch, handler)
    result = read_targets(times[0], times[-1])
    assert len(calls) == 1
    assert result['source'] == 'clio-normalized-hourly-v1'
    assert result['points'] == [{'valid_time': time.isoformat(), 'metric': 'v', 'value': 400., 'sample_count': None}
                                for time in times[:-1]]


def test_hourly_query_converts_offsets_to_utc_and_preserves_fractional_precision():
    from prophet.services.inputs.clio import read_hourly_history

    def handler(request):
        assert request.url.params['from'] == '2026-09-12T12:00:00Z'
        assert request.url.params['to'] == '2026-09-12T12:00:01.000000001Z'
        return httpx.Response(200, json={'success': True, 'data': {'interval': '1h', 'points': []}})

    with httpx.Client(base_url='http://clio', transport=httpx.MockTransport(handler)) as client:
        start = pd.Timestamp('2026-09-12T14:00:00+02:00')
        end = pd.Timestamp('2026-09-12T14:00:01.000000001+02:00')
        assert read_hourly_history(client, start, end, ('v',)) == []


@pytest.mark.parametrize('failure', ['http', 'interval'])
def test_verification_rejects_failed_or_incompatible_reads(monkeypatch, failure):
    from prophet.services.verification import read_targets
    def handler(request):
        return httpx.Response(503) if failure == 'http' else httpx.Response(200, json={
            'success': True, 'data': {'interval': '5m', 'points': []}})
    configure(monkeypatch, handler)
    with pytest.raises((httpx.HTTPStatusError, ValueError)):
        read_targets(NOW-timedelta(days=1), NOW)


def test_verification_empty_observations(monkeypatch):
    from prophet.services.verification import read_targets
    configure(monkeypatch, lambda _: httpx.Response(200, json={
        'success': True, 'data': {'interval': '1h', 'points': []}}))
    assert read_targets(NOW-timedelta(days=1), NOW)['points'] == []


def test_verification_targets_preserve_hourly_values_and_gaps():
    from prophet.services.verification import targets
    points = [
        {'time': '2026-01-01T00:00:00Z', 'bz': -12., 'bt': 13., 'v': 400., 'wind_time_basis': 'l1'},
        {'time': '2026-01-01T00:30:00Z', 'v': 500., 'wind_time_basis': 'l1'},
        {'time': '2026-01-01T01:00:00Z', 'v': 200., 'kp': 5., 'wind_time_basis': 'near_earth'},
        {'time': '2026-01-01T02:00:00Z', 'v': 600., 'wind_time_basis': 'l1'},
        {'time': '2026-01-01T03:00:00Z', 'v': 1000., 'wind_time_basis': 'l1'},
    ]
    result = targets(points, datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, 3, tzinfo=UTC))
    assert [row['value'] for row in result if row['metric'] == 'v'] == [400., 600.]
    assert next(row for row in result if row['metric'] == 'bt')['value'] == 13
    assert next(row for row in result if row['metric'] == 'bs')['value'] == 12
    assert next(row for row in result if row['metric'] == 'kp')['value'] == 5


def mock_models(monkeypatch):
    from types import SimpleNamespace
    load = Mock(side_effect=lambda service, **_: (
        SimpleNamespace(registry_name=service.registry_name, last_status={}, model_info={}), {'model': 'test', 'sha256': 'test'},
    ))
    compute = Mock(side_effect=lambda service, *args, **kwargs:
                   ForecastResult(service.registry_name, pd.DataFrame({'value': [1]}), {}))
    from forecast import calculation
    from prophet.services.generation import models
    monkeypatch.setattr(models, 'load_model', load)
    monkeypatch.setattr(calculation, 'calculate_snapshot', compute)
    return compute


@pytest.mark.parametrize('selection,artifacts', [
    ('solar-wind-speed', ['plasma_speed_quantile', 'plasma_speed_threshold']),
    ('hmf', ['hmf_total_threshold', 'hmf_southward_threshold']),
    ('dst', ['dst_quantile']),
    ('solar-wind-density', ['plasma_density_quantile']),
    ('solar-wind-temperature', ['plasma_temperature_quantile']),
    ('solar-radiation', ['f10_7_quantile', 's10_quantile', 'm10_quantile', 'y10_quantile']),
])
def test_selected_product_uses_one_snapshot(monkeypatch, selection, artifacts):
    from prophet.services.generation import calculation as generation
    inputs = stored_inputs()
    from pathlib import Path
    compute = mock_models(monkeypatch)
    results = generation.calculate_product(generation.CalculationRequest(selection, inputs, Path('/unused'), {}))
    assert [call.args[0].registry_name for call in compute.call_args_list] == artifacts
    for call in compute.call_args_list:
        assert call.args[1] is inputs
        assert call.kwargs['issue_time'] == NOW
    assert [result.name for result in results] == artifacts


def test_catalog_matches_public_contract():
    from prophet.schemas.forecast_release import PRODUCT_ARTIFACTS
    from prophet.services.generation.products import PRODUCTS
    assert set(PRODUCTS) == set(PRODUCT_ARTIFACTS)
    for name, product in PRODUCTS.items():
        assert product.artifacts == PRODUCT_ARTIFACTS[name]


def test_go_publications_match_versioned_release_artifacts():
    import json
    from pathlib import Path

    from prophet.schemas.forecast_release import RELEASE_ARTIFACTS

    catalog = Path(__file__).parents[1] / 'api-go/internal/publicforecast/catalog.json'
    products = json.loads(catalog.read_text())['products']
    assert {item['name']: tuple(item.get('artifacts') or [v['artifact'] for v in item['variables']])
            for item in products} == RELEASE_ARTIFACTS


def test_temperature_verification_uses_hourly_observations():
    from prophet.services.verification import targets
    points = [{'time': NOW.isoformat(), 't': 100000., 'wind_time_basis': 'l1'},
              {'time': (NOW+timedelta(minutes=30)).isoformat(), 't': 200000., 'wind_time_basis': 'l1'}]
    assert targets(points, NOW, NOW+timedelta(hours=1)) == [
        {'valid_time': NOW.isoformat(), 'metric': 't', 'value': 100000., 'sample_count': None}]


def test_runtime_catalog_selects_explicit_services():
    from forecast.inference.probability import ProbabilityFS
    from forecast.inference.quantile import QuantileFS
    from prophet.services.generation.products import PRODUCTS
    for product, spec in PRODUCTS.items():
        if product in {'solar-wind-events', 'atmospheric-density'}:
            continue
        for model in spec.models:
            service = model.service_class()
            assert service.registry_name == model.artifact
            if model.outputs:
                assert callable(service.forecast_snapshot)
            else:
                assert issubclass(service, (QuantileFS, ProbabilityFS))
            assert service.__module__.startswith('forecast_core.inference.')


def test_assembles_hourly_measurements_published_means_and_solar_indices(monkeypatch):
    means = {'f10_7_81mean': 125., 's10_81mean': 110., 'm10_81mean': 105., 'y10_81mean': 112.}
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path.endswith('/history'):
            payload = stored_inputs().model_dump(mode='json')
            payload['observations']['points'][0].update(v=430., n=4.5, dst=-20.)
            return resource_response(request, payload)
        if request.url.path.endswith('/latest'):
            assert request.headers['Authorization'] == 'Bearer test-token'
            assert request.url.params == httpx.QueryParams({'metrics': ','.join(means)})
            return httpx.Response(200, json={'success': True, 'data': {'samples': {
                metric: {'value': value, 'observed_at': NOW.isoformat()} for metric, value in means.items()
            }}})
        return resource_response(request, stored_inputs().model_dump(mode='json'))
    from forecast.observation_inputs import SourceMeasurement
    from prophet.services.inputs import solar_indices
    monkeypatch.setattr(solar_indices, 'solar_measurements', lambda points, as_of: [
        SourceMeasurement(metric='s10', value=130., observed_at=as_of)])
    configure(monkeypatch, handler)
    result = load_inputs('atmospheric-density')
    assert result.as_of == NOW
    assert next(row for row in result.measurements if row.metric == 'dst').value == -20.
    assert result.speed_observations[0].v == 430.
    assert result.density_observations[0].n == 4.5
    assert result.observations.points[0].s10 == 130.
    assert {row.metric: row.value for row in result.measurements if row.metric.endswith('_81mean')} == means
    assert calls == ['/internal/v1/observations/history'] * 2 + ['/internal/v1/observations/latest']


def test_published_means_are_read_without_a_time_window():
    from prophet.services.inputs.observations import read_published_means

    newer = NOW + timedelta(minutes=5)
    older = NOW - timedelta(days=36)

    def handler(request):
        assert set(request.url.params) == {'metrics'}
        return httpx.Response(200, json={'success': True, 'data': {'samples': {
            'f10_7_81mean': {'value': 125., 'observed_at': NOW.isoformat(), 'extra': 42},
            's10_81mean': {'value': 112., 'observed_at': newer.isoformat()},
            'm10_81mean': {'value': 105., 'observed_at': older.isoformat()},
            'y10_81mean': {'value': None, 'observed_at': NOW.isoformat()},
        }}})

    with httpx.Client(base_url='http://observations', transport=httpx.MockTransport(handler)) as client:
        means = read_published_means(client)
    assert [(row.metric, row.value, row.observed_at) for row in means] == [
        ('f10_7_81mean', 125., NOW), ('s10_81mean', 112., newer), ('m10_81mean', 105., older),
    ]
