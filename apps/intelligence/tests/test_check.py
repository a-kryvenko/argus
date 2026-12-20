import hashlib
import json
from uuid import uuid4

import httpx
import pytest
from intelligence import cli, forecast_inputs


@pytest.fixture
def payload(monkeypatch):
    monkeypatch.setenv('FORECASTS_URL', 'http://prophet-api:8000')
    monkeypatch.setenv('FORECASTS_SERVICE_TOKEN', 'secret-token')
    csv = 'issue_time,valid_time,lead_hours,altitude_km,latitude_deg,rho_kg_m3,rho_lon_p10_kg_m3,rho_lon_p90_kg_m3\n2026-09-13T00:00:00Z,2026-09-13T01:00:00Z,1,400,0,1e-12,8e-13,1.2e-12\n'
    return {'contract_version': 1, 'product': 'atmospheric-density', 'release_id': str(uuid4()), 'run_id': str(uuid4()),
            'published_at': '2026-09-13T00:00:00Z', 'issue_time': '2026-09-13T00:00:00Z',
            'artifacts': [{'name': 'atmospheric_density', 'csv_text': csv, 'sha256': hashlib.sha256(csv.encode()).hexdigest(),
                           'row_count': 1, 'columns': csv.splitlines()[0].split(','), 'model_info': {}}]}


@pytest.mark.parametrize('pinned', [False, True])
def test_valid_release_is_identified_without_claiming_risk_readiness(payload, pinned):
    def respond(request):
        assert request.headers['Authorization'] == 'Bearer secret-token'
        suffix = f"releases/{payload['release_id']}" if pinned else 'latest'
        assert request.url.path == '/internal/v1/forecasts/atmospheric-density/' + suffix
        return httpx.Response(200, json=payload)
    result = cli.check('atmospheric-density', release_id=payload['release_id'] if pinned else None,
                       transport=httpx.MockTransport(respond))
    assert result['release_id'] == payload['release_id']
    assert result['run_id'] == payload['run_id']
    assert result['status'] == 'ok' and 'mode' not in result
    assert result['risk_assessment'] is None


@pytest.mark.parametrize('failure', ['checksum', 'version', 'missing', 'wrong-artifact', 'wrong-release', 'wrong-product', 'too-large', 'unauthorized', 'unavailable'])
def test_invalid_inputs_never_report_success(payload, failure, monkeypatch):
    product, release_id = 'atmospheric-density', None
    if failure == 'checksum': payload['artifacts'][0]['csv_text'] += 'bad'
    if failure == 'version': payload['contract_version'] = 2
    if failure == 'missing': payload['artifacts'] = []
    if failure == 'wrong-artifact': payload['artifacts'][0]['name'] = 'solar_wind_events'
    if failure == 'wrong-release': release_id = uuid4()
    if failure == 'wrong-product': product = 'solar-wind-events'
    if failure == 'too-large': monkeypatch.setattr(forecast_inputs, 'MAX_RESPONSE_BYTES', 10)
    status = 401 if failure == 'unauthorized' else 503 if failure == 'unavailable' else 200
    with pytest.raises((ValueError, httpx.HTTPError)):
        cli.check(product, release_id=release_id, transport=httpx.MockTransport(lambda r: httpx.Response(status, json=payload)))


def test_cli_failure_is_nonzero_and_does_not_leak_inputs(monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['intelligence', 'check'])
    def fail(*args, **kwargs): raise ValueError('secret-token and payload')
    monkeypatch.setattr(cli, 'check', fail)
    with pytest.raises(SystemExit) as result:
        cli.main()
    assert result.value.code == 1
    output = capsys.readouterr().out
    assert 'secret-token' not in output and json.loads(output)['status'] == 'error'


@pytest.mark.parametrize('command', ['process', 'refresh', 'status', 'worker dst', 'check dst'])
def test_obsolete_processing_commands_are_not_available(command):
    with pytest.raises(SystemExit) as result:
        cli.main(command.split())
    assert result.value.code == 2


def set_csv(payload, content):
    payload['artifacts'][0].update(csv_text=content, columns=content.splitlines()[0].split(','),
                                   sha256=hashlib.sha256(content.encode()).hexdigest())


@pytest.mark.parametrize('failure', ['missing', 'nan', 'inf', 'rows', 'issue'])
def test_check_rejects_bad_density_with_valid_checksum(payload, failure):
    artifact = payload['artifacts'][0]
    content = artifact['csv_text']
    if failure == 'missing':
        content = content.replace('rho_kg_m3', 'unrelated')
    elif failure == 'rows':
        artifact['row_count'] = 2
    elif failure == 'issue':
        payload['issue_time'] = '2026-09-10T00:00:00Z'
    else:
        content = content.replace('1e-12', failure)
    set_csv(payload, content)
    with pytest.raises(ValueError):
        cli.check(payload['product'], transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))


def test_event_input_needs_only_assessment_fields(payload):
    import csv
    import io

    payload['product'] = 'solar-wind-events'
    payload['artifacts'][0]['name'] = 'solar_wind_events'
    stamp = payload['issue_time']
    report = {'issue_time': stamp, 'source_status': {}, 'events': [], 'extra': 'private'}
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['issue_time', 'valid_time', 'lead_hours', 'report_json'])
    writer.writerow([stamp, stamp, 0, json.dumps(report)])
    set_csv(payload, stream.getvalue())
    result = cli.check(payload['product'], transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)))
    assert result['status'] == 'ok'
    assert 'private' not in json.dumps(result)
