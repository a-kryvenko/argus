"""Forecasts and observations read for the notification rules, and messages handed to push services."""
import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
import requests
from dashboard.services.notifications import push
from dashboard.services.notifications.rules import Arrival, Chances
from dashboard.services.notifications.sources import read_conditions
from httpx import AsyncClient, MockTransport, Response
from pywebpush import WebPushException

ISSUED = '2026-12-27T12:00:00Z'
TARGET = datetime(2026, 12, 27, 15, tzinfo=UTC)


def cme(cme_id, **changes):
    return {'event_id': cme_id, 'kind': 'cme', 'status': 'predicted_hit', 'arrival_target': 'Earth',
            'arrival_at': '2026-12-28T06:00:00Z', 'glancing_blow': False, **changes}


def threshold(artifact, column, chance):
    return {'issue_time': ISSUED, 'artifacts': [
        {'name': 'other', 'csv_text': ''},
        {'name': artifact, 'csv_text': f'valid_time,{column}\n2026-12-27 15:00:00+00:00,{chance}\n'}]}


def events_release():
    report = json.dumps({'padding': 'x' * 200_000, 'events': [
        cme('direct'), cme('glancing', glancing_blow=True), cme('unknown', glancing_blow=None), cme('elapsed', status='prediction_elapsed'),
        cme('miss', status='no_predicted_hit', arrival_target=None, arrival_at=None),
        cme('stream', kind='hss')]})
    cell = report.replace('"', '""')
    return {'issue_time': ISSUED, 'artifacts': [{'name': 'solar_wind_events', 'csv_text': f'report_json\n"{cell}"\n'}]}


RESPONSES = {
    '/internal/v1/observations/operational': {'success': True, 'data': {
        'kp': {'points': [{'observed_at': ISSUED, 'value': 4.67}, {'observed_at': ISSUED, 'value': 9, 'quality': 'flagged'}]},
        'v': {'points': [{'observed_at': ISSUED, 'value': 512}, {'observed_at': ISSUED, 'value': None}]}}},
    '/internal/v1/forecasts/geomagnetic-activity/latest': threshold('kp_threshold', 'p_kp_ge_5', 0.25),
    '/internal/v1/forecasts/solar-wind-speed/latest': threshold('plasma_speed_threshold', 'p_v_ge_600', 0.75),
    '/internal/v1/forecasts/solar-wind-events/latest': events_release(),
}


def read(monkeypatch, responses):
    for name in ('OBSERVATIONS', 'FORECASTS'):
        monkeypatch.setenv(f'{name}_URL', 'http://internal.test')
        monkeypatch.setenv(f'{name}_SERVICE_TOKEN', 'token')

    async def main():
        def answer(request):
            body = responses.get(request.url.path)
            return Response(404) if body is None else Response(200, json=body)
        async with AsyncClient(transport=MockTransport(answer)) as client:
            return await read_conditions(client)
    return asyncio.run(main())


def test_conditions_come_from_published_data(monkeypatch):
    conditions = read(monkeypatch, RESPONSES)
    issued = datetime(2026, 12, 27, 12, tzinfo=UTC)
    assert conditions.kp == [(issued, 4.67)]
    assert conditions.speed == [(issued, 512.0)]
    assert conditions.storm == Chances(issued, [(TARGET, 0.25)])
    assert conditions.fast_wind == Chances(issued, [(TARGET, 0.75)])
    assert conditions.arrivals == [Arrival('direct', datetime(2026, 12, 28, 6, tzinfo=UTC))]
    # No L1 front has been released yet.
    assert conditions.fast_storm is None


def test_a_broken_source_leaves_the_others(monkeypatch):
    broken = {**RESPONSES, '/internal/v1/observations/operational': {'success': True, 'data': {}},
              '/internal/v1/forecasts/geomagnetic-activity/latest': threshold('kp_threshold', 'p_kp_ge_5', 'nan')}
    conditions = read(monkeypatch, broken)
    assert (conditions.kp, conditions.speed, conditions.storm) == (None, None, None)
    assert conditions.fast_wind is not None and conditions.arrivals is not None


@pytest.mark.parametrize(('endpoint', 'expected'), [
    ('https://fcm.googleapis.com/fcm/send/abc', True),
    ('https://updates.push.services.mozilla.com/wpush/v2/abc', True),
    ('https://web.push.apple.com/abc', True),
    ('https://wns2-par02p.notify.windows.com/w/?token=abc', True),
    ('http://fcm.googleapis.com/fcm/send/abc', False),
    ('https://fcm.googleapis.com:8443/abc', False),
    ('https://fcm.googleapis.com.example.com/abc', False),
    ('https://user@fcm.googleapis.com/abc', False),
    ('https://evil-fcm.googleapis.com/abc', False),
    ('https://intelligence.argus.local/internal', False),
    ('https://[broken', False),
    # `requests` ends the host at the backslash, `urllib` does not.
    ('https://attacker.example\\.push.apple.com/x', False),
    ('https://attacker.example\t.push.apple.com/x', False),
    ('https://attacker.example#.push.apple.com/x', False),
])
def test_only_browser_push_services_are_called(endpoint, expected):
    assert push.is_push_service(endpoint) is expected


@pytest.mark.parametrize(('error', 'expected'), [
    (WebPushException('gone', response=Mock(status_code=410)), push.DeviceGone),
    (WebPushException('unknown', response=Mock(status_code=404)), push.DeviceGone),
    (WebPushException('busy', response=Mock(status_code=503)), push.PushUnavailable),
    (requests.ConnectionError('https://fcm.googleapis.com/secret'), push.PushUnavailable),
])
def test_a_push_failure_is_reported_without_the_address(monkeypatch, error, expected):
    monkeypatch.setenv('VAPID_PRIVATE_KEY', push.create_private_key())
    monkeypatch.setattr(push, 'webpush', Mock(side_effect=error))
    with pytest.raises(expected) as raised:
        asyncio.run(push.send_push('https://fcm.googleapis.com/secret', 'key', 'auth', {}, ttl=60))
    assert 'secret' not in str(raised.value)


def test_a_push_service_cannot_redirect_the_server(monkeypatch):
    visited = []

    def answer(_, request, **options):
        visited.append(request.url)
        response = requests.Response()
        response.status_code, response.url, response.request = 307, request.url, request
        response.headers['Location'] = 'http://internal.test/'
        response._content = b''
        return response
    monkeypatch.setattr('requests.adapters.HTTPAdapter.send', answer)
    monkeypatch.setenv('VAPID_PRIVATE_KEY', push.create_private_key())
    monkeypatch.setenv('MAIL_REPLY_TO', 'support@argus.test')
    # Any point of the curve serves as the browser's key.
    with pytest.raises(push.PushUnavailable, match='TooManyRedirects'):
        asyncio.run(push.send_push('https://fcm.googleapis.com/a', push.public_key(), 'A' * 22, {}, ttl=60))
    assert visited == ['https://fcm.googleapis.com/a']


def test_push_is_off_without_a_key():
    assert push.public_key() is None
    with pytest.raises(push.PushUnavailable):
        asyncio.run(push.send_push('https://fcm.googleapis.com/a', 'key', 'auth', {}, ttl=60))
