import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import partial
from threading import Event
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from intelligence import drag, forecast_inputs, main
from intelligence_core.api import ForecastInput, LeoDragAssessment, LeoDragRequest

REQUEST = {'altitude_km': 400, 'inclination_deg': 51.6, 'mass_kg': 100,
           'effective_area_m2': 1, 'drag_coefficient': 2.2, 'horizon_hours': 24}


@pytest.fixture
def release(monkeypatch):
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    frame = pd.DataFrame([
        {'issue_time': now, 'observed_at': now-timedelta(days=1), 'valid_time': now+timedelta(hours=i),
         'lead_hours': i, 'driver_mode': 'observed_persistence', 'background_method': 'trailing_81_daily_values',
         'dtc_method': 'causal_dst_ap_v1', 'history_start': now-timedelta(days=85), 'dtc_observed_at': now,
         'altitude_km': h, 'latitude_deg': lat, 'rho_kg_m3': 1e-12,
         'rho_lon_p10_kg_m3': 0.8e-12, 'rho_lon_p90_kg_m3': 1.2e-12}
        for i in range(49) for h in (200, 400, 800) for lat in (-90, 0, 90)])

    def build(frame):
        csv = frame.to_csv(index=False)
        return ForecastInput(release_id=uuid4(), run_id=uuid4(), product='atmospheric-density',
                               issue_time=frame.issue_time.iloc[0], published_at=frame.issue_time.iloc[0],
                               artifacts=[{'name': 'atmospheric_density', 'csv_text': csv,
                                           'sha256': hashlib.sha256(csv.encode()).hexdigest(),
                                           'row_count': len(frame), 'columns': list(frame.columns), 'model_info': {}}])
    monkeypatch.setattr(drag, '_latest_density', drag._DensityCache())
    monkeypatch.setattr(drag, 'fetch_release', lambda _, **kwargs: build(frame))
    monkeypatch.setattr(drag, 'get_config', lambda: SimpleNamespace(models_registry={'models': {'atmospheric_density': {'max_age_hours': 6}}}))
    monkeypatch.setenv('INTELLIGENCE_SERVICE_TOKEN', 'impact-token')
    return frame


@pytest.fixture
def backend(monkeypatch):
    module = ModuleType('intelligence_core.api')
    module.ModelDomainError = type('ModelDomainError', (ValueError,), {})
    module.result = object()
    module.calls = []
    def assess(request, **kwargs):
        module.calls.append((request, kwargs))
        return module.result
    module.assess_density = assess
    monkeypatch.setitem(__import__('sys').modules, 'intelligence_core.api', module)
    return module


def test_validated_release_and_request_are_delegated(release, backend):
    request = LeoDragRequest(**REQUEST)
    assert drag.assess_drag(request) is backend.result
    supplied_request, arguments = backend.calls[0]
    assert supplied_request == request
    assert arguments['density'].issue_time == release.issue_time.iloc[0]
    assert arguments['density'].observed_at == release.observed_at.iloc[0]
    assert arguments['release_id'] is not None
    assert arguments['computed_at'] >= arguments['density'].issue_time


def test_latest_drag_reuses_conditional_grid_and_loads_a_new_release(release, backend, monkeypatch):
    first = drag.fetch_release('atmospheric-density')
    release['rho_kg_m3'] *= 1.1
    second = drag.fetch_release('atmospheric-density')
    requests = []

    def respond(request):
        assert request.url.path == '/internal/v1/forecasts/atmospheric-density/latest'
        requests.append(request.headers.get('If-None-Match'))
        if len(requests) == 2:
            return httpx.Response(304, headers={'ETag': f'"{first.release_id}"'})
        if len(requests) == 4:
            return httpx.Response(503)
        selected = first if len(requests) == 1 else second
        return httpx.Response(200, content=selected.model_dump_json())

    monkeypatch.setenv('FORECASTS_URL', 'https://prophet.test')
    monkeypatch.setenv('FORECASTS_SERVICE_TOKEN', 'test-token')
    monkeypatch.setattr(drag, 'fetch_release', partial(forecast_inputs.fetch_release, transport=httpx.MockTransport(respond)))
    request = LeoDragRequest(**REQUEST)
    for _ in range(3):
        assert drag.assess_drag(request) is backend.result
    with pytest.raises(drag.DragNotReadyError):
        drag.assess_drag(request)

    cold, hit, updated = [arguments for _, arguments in backend.calls]
    assert requests == [None, f'"{first.release_id}"', f'"{first.release_id}"', f'"{second.release_id}"']
    assert hit['density'] is cold['density']
    assert hit['computed_at'] >= cold['computed_at']
    assert updated['release_id'] == second.release_id
    assert updated['density'].predictions[0].cells[0].rho_kg_m3 != hit['density'].predictions[0].cells[0].rho_kg_m3


def test_cached_grid_is_rejected_after_the_freshness_limit(release, backend, monkeypatch):
    current = drag.fetch_release('atmospheric-density')
    times = iter([current.issue_time, current.issue_time + timedelta(hours=6, seconds=1)])
    monkeypatch.setattr(drag, 'datetime', SimpleNamespace(now=lambda _: next(times)))
    monkeypatch.setattr(drag, 'fetch_release', lambda _, known_release_id: current if known_release_id is None else None)
    request = LeoDragRequest(**REQUEST)
    assert drag.assess_drag(request) is backend.result
    with pytest.raises(drag.DragNotReadyError):
        drag.assess_drag(request)
    assert len(backend.calls) == 1


def test_request_reuses_in_flight_density_warmup(release, backend, monkeypatch):
    current = drag.fetch_release('atmospheric-density')
    started, joined, finish = Event(), Event(), Event()

    class PendingDensity(Future):
        def result(self, timeout=None):
            joined.set()
            return super().result(timeout)

    def fetch(product, known_release_id):
        assert product == 'atmospheric-density' and known_release_id is None
        started.set()
        assert finish.wait(timeout=5)
        return current

    monkeypatch.setattr(drag, 'Future', PendingDensity)
    monkeypatch.setattr(drag, 'fetch_release', fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        preload = pool.submit(drag.refresh_drag_density)
        try:
            assert started.wait(timeout=5)
            request = pool.submit(drag.assess_drag, LeoDragRequest(**REQUEST))
            assert joined.wait(timeout=5)
        finally:
            finish.set()
        preload.result(timeout=5)
        assert request.result(timeout=5) is backend.result
    assert len(backend.calls) == 1
    assert backend.calls[0][1]['release_id'] == current.release_id


@pytest.mark.parametrize('failure', ['stale', 'future', 'wrong-mode', 'partial', 'hole', 'negative', 'duplicate', 'time'])
def test_invalid_density_is_unavailable(release, backend, failure):
    if failure in ('stale', 'future'):
        for name in ('issue_time', 'valid_time', 'observed_at', 'dtc_observed_at', 'history_start'):
            release[name] += timedelta(hours=-7 if failure == 'stale' else 2)
    elif failure == 'wrong-mode':
        release['driver_mode'] = 'forecast'
    elif failure == 'partial':
        release.drop(release.index[-1], inplace=True)
    elif failure == 'hole':
        release.drop(release[(release.altitude_km == 400) & (release.latitude_deg == 0)].index, inplace=True)
    elif failure == 'negative':
        release.loc[0, 'rho_kg_m3'] = -1
    elif failure == 'duplicate':
        release.loc[1] = release.loc[0]
    else:
        release.loc[0, 'valid_time'] += timedelta(hours=1)
    with TestClient(main.app) as client:
        response = client.post('/internal/v1/risks/leo-drag', json=REQUEST,
                               headers={'Authorization': 'Bearer impact-token'})
    assert response.status_code == 503


def test_auth_and_domain_errors(release, backend, monkeypatch):
    with TestClient(main.app) as client:
        assert client.post('/internal/v1/risks/leo-drag', json=REQUEST).status_code == 401
        assert client.post('/internal/v1/risks/leo-drag', json=REQUEST,
                           headers={'Authorization': 'Bearer wrong'}).status_code == 401
        def fail(**kwargs):
            raise backend.ModelDomainError('Outside grid')
        monkeypatch.setattr(backend, 'assess_density', lambda *args, **kwargs: fail(**kwargs))
        assert client.post('/internal/v1/risks/leo-drag', json=REQUEST,
                           headers={'Authorization': 'Bearer impact-token'}).status_code == 422
        monkeypatch.delenv('INTELLIGENCE_SERVICE_TOKEN')
        assert client.post('/internal/v1/risks/leo-drag', json=REQUEST).status_code == 503


def test_real_backend_end_to_end(release, monkeypatch):
    pytest.importorskip('intelligence_core.api')
    inputs = {**REQUEST, 'horizon_hours': 48}
    headers = {'Authorization': 'Bearer impact-token'}
    public_path = '/internal/v1/public-risks/leo-drag'
    with TestClient(main.app) as client:
        result_response = client.post('/internal/v1/risks/leo-drag', json=inputs, headers=headers)
        assert result_response.status_code == 200, result_response.text
        result = result_response.json()
        assessment = LeoDragAssessment.model_validate(result)
        monkeypatch.setattr(main, 'assess_drag', lambda _: assessment)
        assert client.post(public_path, json=inputs).status_code == 401
        public = client.post(public_path, json=inputs, headers=headers)
        assert public.status_code == 200

    expected = {key: value for key, value in result.items() if key not in {'model', 'source'}}
    expected['source'] = {key: result['source'][key] for key in (
        'release_id', 'issue_time', 'observed_at', 'dtc_observed_at', 'geomagnetic_observed_at', 'driver_mode',
    )}
    expected['source']['background_interpolated'] = False
    public_data = public.json()
    metadata = public_data.pop('meta')
    assert public_data == expected
    assert metadata['model'] == result['model']
    assert metadata['source']['model'] == result['source']['density_model']
    assert metadata['source']['dtc_method'] == result['source']['dtc_method']
    assert len(result['predictions']) == 49
    assert 0 < result['estimated_altitude_loss_m'] < 1000
    assert result['predictions'][-1]['estimated_altitude_loss_m'] == result['estimated_altitude_loss_m']


def test_dtm_provenance_reaches_drag_assessment(release, backend):
    release['model'] = 'DTM2020'
    release['geomagnetic_method'] = 'ap_to_kp_lag3h_mean24h_v1'
    release['geomagnetic_observed_at'] = release.issue_time - timedelta(hours=3)
    release['dtc_method'] = None
    release['dtc_observed_at'] = None
    drag.assess_drag(LeoDragRequest(**REQUEST))
    density = backend.calls[0][1]['density']
    assert density.model == 'DTM2020'
    assert density.geomagnetic_method == 'ap_to_kp_lag3h_mean24h_v1'
    assert density.dtc_method is None
    assert density.dtc_observed_at is None
