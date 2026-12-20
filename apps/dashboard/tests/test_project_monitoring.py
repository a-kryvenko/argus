import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from dashboard.routers.dashboard import project_monitoring
from dashboard.services import project_status as monitoring
from fastapi import Response

NOW = datetime(2026, 9, 17, 12, tzinfo=UTC)


def forecast_payload(product='dst', **changes):
    identifier = '00000000-0000-4000-8000-000000000001'
    stamp = NOW.isoformat()
    return {'product': product, 'assessed_at': stamp,
            'current_release': {'release_id': identifier, 'run_id': identifier, 'issue_time': stamp,
                                'published_at': stamp, 'started_at': stamp},
            'release_age_hours': 0, 'existing_public_max_age_hours': 12,
            'freshness': 'within_age_limit', 'latest_attempt': None,
            'latest_attempt_artifacts': [], **changes}


@pytest.mark.parametrize('forecast_unavailable', [False, True])
def test_each_dashboard_request_reads_current_service_status(monkeypatch, forecast_unavailable):
    policies = monitoring.get_config().project_config['dashboard']['observations']
    monkeypatch.setenv('OBSERVATIONS_URL', 'http://clio')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'observation-secret')
    monkeypatch.setenv('FORECASTS_URL', 'http://prophet')
    monkeypatch.setenv('FORECASTS_SERVICE_TOKEN', 'forecast-secret')
    requests = []
    latest = '/internal/v1/observations/latest'
    files = '/internal/v1/files'
    file_metrics = [metric for metric in policies if policies[metric].get('kind') == 'file']

    def respond(request):
        path = request.url.path
        requests.append((request.url.host, path, request.headers['Authorization']))
        now = datetime.now(UTC)
        stamp = now.isoformat()
        if path == latest:
            assert not request.url.params
            samples = {metric: {'observed_at': stamp, 'received_at': stamp, 'value': 1}
                       for metric in policies if metric not in file_metrics}
            return httpx.Response(200, json={'success': True, 'data': {'samples': samples}})
        if path == files:
            assert request.url.params == httpx.QueryParams({'observation': ','.join(file_metrics)})
            rows = []
            for metric in file_metrics:
                row = {'observation': metric, 'observed_at': stamp, 'file': {'timestamp': stamp}}
                if metric.endswith('_browse'):
                    row.update(observed_at=(now - timedelta(days=1)).isoformat(), source_updated_at=stamp)
                rows.append(row)
            return httpx.Response(200, json={'success': True, 'data': rows})
        return httpx.Response(503 if forecast_unavailable else 200,
            json={'products': [forecast_payload(p) for p in ('new-product', 'dst')]})
    response = Response()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return (await project_monitoring(response, client)).data, (await project_monitoring(Response(), client)).data

    result, second = asyncio.run(run())
    assert response.headers['Cache-Control'] == 'no-store'
    assert result['status'] == ('degraded' if forecast_unavailable else 'ok')
    assert result['observations']['status'] == 'ok'
    if forecast_unavailable:
        assert result['forecasts'] == []
        assert result['forecast_error'] == 'Forecast diagnostics unavailable'
    else:
        assert [item['product'] for item in result['forecasts']] == ['new-product', 'dst']
        assert all(item['status'] == 'ok' for item in result['forecasts'])
        assert set(result) == {'status', 'observations', 'forecasts', 'checked_at', 'stale'}
    expected = [
        ('clio', files, 'Bearer observation-secret'),
        ('clio', latest, 'Bearer observation-secret'),
        ('prophet', '/internal/v1/forecasts/status', 'Bearer forecast-secret')]
    assert sorted(requests[:3]) == sorted(requests[3:]) == expected
    assert second['checked_at'] >= result['checked_at']
    assert second['stale'] is False



def test_forecast_keeps_release_when_latest_generation_failed(monkeypatch):
    monkeypatch.setenv('FORECASTS_URL', 'http://prophet')
    monkeypatch.setenv('FORECASTS_SERVICE_TOKEN', 'test')
    identifier = '00000000-0000-4000-8000-000000000001'
    payload = {'product': 'dst', 'assessed_at': NOW.isoformat(),
        'current_release': {'release_id': identifier, 'run_id': identifier, 'issue_time': NOW.isoformat(),
                            'published_at': NOW.isoformat(), 'started_at': NOW.isoformat()},
        'release_age_hours': 0, 'existing_public_max_age_hours': 24, 'freshness': 'within_age_limit',
        'latest_attempt': {'run_id': identifier, 'status': 'failed', 'started_at': NOW.isoformat(),
                           'error': 'private database credentials'}, 'latest_attempt_artifacts': []}
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={'products': [
            payload if p == 'dst' else forecast_payload(p) for p in ('new-product', 'dst')]}))) as client:
            return await monitoring.forecast_status(client)
    result = next(item for item in asyncio.run(run()) if item['product'] == 'dst')
    assert result['status'] == 'warning'
    assert result['current_release']['published_at'] == NOW.isoformat().replace('+00:00', 'Z')
    assert 'private' not in result['latest_attempt']['error']


def test_malformed_observation_only_marks_affected_metric_unavailable(monkeypatch):
    config = {'dashboard': {'observations': {metric: {'freshness_minutes': 10} for metric in ('v', 'n', 't', 'bz')}}}
    monkeypatch.setattr(monitoring, 'get_config', lambda: SimpleNamespace(project_config=config))
    monkeypatch.setenv('OBSERVATIONS_URL', 'http://clio')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'test-token')
    stamp = datetime.now(UTC)
    payload = {'success': True, 'data': {'samples': {
        'v': {'observed_at': stamp.isoformat(), 'received_at': 'unknown', 'value': 450},
        'n': {'observed_at': stamp.replace(tzinfo=None).isoformat(), 'value': 4.1},
        't': {'observed_at': {'bad': True}, 'value': 100000},
        'bz': {'observed_at': stamp.isoformat(), 'value': -3, 'quality': 'flagged'},
    }}}

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
            return await monitoring.observation_status(client)

    status = asyncio.run(run())
    assert status['status'] == 'degraded'
    assert {point['metric']: point['status'] for point in status['measurements']} == {
        'v': 'fresh', 'n': 'unavailable', 't': 'unavailable', 'bz': 'unavailable',
    }
    assert status['measurements'][0]['received_at'] is None


def test_file_diagnostic_degrades_without_losing_numeric_samples(monkeypatch):
    config = {'dashboard': {'observations': {'v': {'freshness_minutes': 10},
                                       'aia_171_browse': {'kind': 'file', 'freshness_minutes': 120}}}}
    monkeypatch.setattr(monitoring, 'get_config', lambda: SimpleNamespace(project_config=config))
    monkeypatch.setenv('OBSERVATIONS_URL', 'http://clio')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'test-token')
    stamp = datetime.now(UTC).isoformat()

    def respond(request):
        if request.url.path.endswith('/files'):
            return httpx.Response(503)
        return httpx.Response(200, json={'success': True, 'data': {'samples': {
            'v': {'observed_at': stamp, 'received_at': stamp, 'value': 450},
        }}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            return await monitoring.observation_status(client)

    status = asyncio.run(run())
    assert status['status'] == 'degraded'
    assert {point['metric']: point['status'] for point in status['measurements']} == {
        'v': 'fresh', 'aia_171_browse': 'unavailable',
    }


def test_forecast_status_keeps_other_products_when_partial(monkeypatch):
    monkeypatch.setenv('FORECASTS_URL', 'http://prophet')
    monkeypatch.setenv('FORECASTS_SERVICE_TOKEN', 'test-token')
    payload = {'products': [
        forecast_payload('dst', note='internal diagnostic detail'),
        forecast_payload('geomagnetic-activity', current_release=None),
        forecast_payload('solar-wind-speed', current_release={'issue_time': 'invalid'}),
    ]}

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))) as client:
            return await monitoring.forecast_status(client)

    statuses = {item['product']: item for item in asyncio.run(run())}
    assert statuses['dst']['status'] == 'ok'
    assert 'note' not in statuses['dst']
    assert statuses['geomagnetic-activity']['status'] == 'warning'
    assert statuses['solar-wind-speed']['status'] == 'unknown'
    assert 'atmospheric-density' not in statuses


def test_monitoring_only_publishes_dashboard_fields():
    payload = forecast_payload()
    payload['current_release']['input_diagnostics'] = {'token': 'secret'}
    payload['latest_attempt_artifacts'] = [
        {'name': 'dst', 'status': 'skipped', 'error': 'secret', 'internal': 'secret'},
    ]
    payload['latest_attempt'] = {
        'status': 'succeeded', 'started_at': NOW.isoformat(), 'input_diagnostics': {'token': 'secret'},
        'publication': {'reason': 'secret'}, 'error': 'secret',
    }
    status, = monitoring.forecast_diagnostics({'products': [payload]})
    assert status['status'] == 'ok'
    assert set(status['current_release']) == {'issue_time', 'published_at'}
    assert set(status['latest_attempt']) == {'status', 'started_at', 'finished_at', 'error'}
    assert 'latest_attempt_artifacts' not in status
    assert 'secret' not in str(status)


def test_empty_product_list_is_successful(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(monitoring, 'observation_status', AsyncMock(return_value={'status': 'ok'}))
    monkeypatch.setattr(monitoring, 'read_status', AsyncMock(return_value={'products': []}))
    result = asyncio.run(monitoring.read_project_status(None))
    assert result['forecasts'] == []
    assert 'forecast_error' not in result
    assert result['status'] == 'ok'


def test_dashboard_status_is_derived_from_values_and_configured_freshness(monkeypatch):
    config = SimpleNamespace(project_config={'dashboard': {'observations': {
        'bz': {'freshness_minutes': 10}, 'dst': {'freshness_minutes': 120, 'interval_minutes': 60}, 'v': {'freshness_minutes': 10}}}})
    monkeypatch.setattr(monitoring, 'get_config', lambda: config)
    result = monitoring.status_from_observations({
        'bz': {'observed_at': (NOW-timedelta(minutes=11)).isoformat(), 'received_at': NOW.isoformat(), 'usable': True},
        'dst': {'observed_at': (NOW-timedelta(hours=2)).isoformat(), 'usable': True},
    }, now=NOW)
    values = {item['metric']: item for item in result['measurements']}
    assert values['bz']['status'] == 'delayed' and values['bz']['received_at'] == NOW
    assert values['dst']['status'] == 'fresh' and values['dst']['age_seconds'] == 3600
    assert values['v']['status'] == 'unavailable'
    assert result['status'] == 'degraded'
