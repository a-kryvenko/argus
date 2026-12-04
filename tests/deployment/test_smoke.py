"""Deployment smoke checks, including rollback to older Clio slots."""
import importlib.util
import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

spec = importlib.util.spec_from_file_location(
    'smoke', Path(__file__).resolve().parents[2] / 'scripts/deployment/smoke.py')
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


@pytest.mark.parametrize('payload,error', [
    ({'success': True, 'data': {'samples': {}}}, None),
    ({'success': True, 'data': {'points': []}}, None),
    ({'success': True, 'data': {'solar_wind': {}, 'geomagnetic': {}}}, 'Invalid latest observations'),
    ({'success': False, 'data': {'samples': {}}}, 'Invalid latest observations'),
    (None, 'returned 503'),
])
def test_clio_smoke_uses_latest_contract(monkeypatch, payload, error):
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append(request)
            if request.full_url.endswith('/health/ready'):
                data = {}
            else:
                assert request.full_url == 'http://clio/internal/v1/observations/latest'
                assert request.get_header('Authorization') == 'Bearer test-token'
                if payload is None:
                    raise HTTPError(request.full_url, 503, 'Unavailable', {}, None)
                data = payload
            response = io.BytesIO(json.dumps(data).encode())
            response.status = 200
            response.headers = {}
            return response

    monkeypatch.setattr(smoke, 'build_opener', lambda *args: Opener())
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'test-token')
    options = {'service': 'clio', 'base': 'http://clio'}
    if error:
        with pytest.raises(RuntimeError, match=error):
            smoke.check(options)
    else:
        smoke.check(options)
    assert len(calls) == 2


@pytest.mark.parametrize('status', [401, 200, 503])
def test_dashboard_smoke_requires_a_session(monkeypatch, status):
    calls = []

    class Opener:
        def open(self, request, timeout):
            path = request.full_url.removeprefix('http://api')
            calls.append(path)
            assert request.get_method() == 'GET'
            assert request.get_header('Cookie') is None
            assert request.get_header('Authorization') is None
            if path != '/api/v1/health/ready':
                assert path == '/api/v1/dashboard/me'
                if status != 200:
                    raise HTTPError(request.full_url, status, 'Dashboard response', {}, None)
            response = io.BytesIO(b'{}')
            response.status = 200
            response.headers = {}
            return response

    monkeypatch.setattr(smoke, 'build_opener', lambda *args: Opener())
    options = {'service': 'api', 'base': 'http://api'}
    if status == 401:
        smoke.check(options)
    else:
        with pytest.raises(RuntimeError, match='Dashboard'):
            smoke.check(options)
    assert calls == ['/api/v1/health/ready', '/api/v1/dashboard/me']


def test_routed_dashboard_smoke_waits_for_expected_slot(monkeypatch):
    slots = iter(['api-blue', 'api-green'])
    calls = []

    class Opener:
        def open(self, request, timeout):
            calls.append(request.full_url)
            headers = {'X-Argus-Upstream': next(slots)}
            raise HTTPError(request.full_url, 401, 'Unauthorized', headers, None)

    monkeypatch.setattr(smoke, 'build_opener', lambda *args: Opener())
    monkeypatch.setattr(smoke.time, 'sleep', lambda _: None)
    smoke.check({'service': 'api', 'base': 'http://router', 'expected_upstream': 'api-green'})
    assert calls == ['http://router/api/v1/dashboard/me'] * 2
