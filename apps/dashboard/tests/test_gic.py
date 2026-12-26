import asyncio
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import parse_qs
from zipfile import ZipFile

import httpx
import pytest
from dashboard.db.session import get_request_db_session
from dashboard.main import create_app
from dashboard.services.authentication import current_user
from dashboard.services.gic import MagnetometerMonitor, station_variation
from dashboard.services.gic_data import (
    FMI_STATIONS,
    fmi_minutes,
    ign_minutes,
    minute_variations,
)
from dashboard.services.gic_physics import (
    REFERENCE_PROJECTION_MINUTES,
    baseline_reference_fields,
    reference_line,
)
from gic import MINUTE, REFERENCE_HISTORY_MINUTES, reference_fields


def fmi_sample(time, x, y):
    return f'{time:%Y %m %d %H %M %S} {x} {y} 45000\n'


def fmi_file(start):
    rows = []
    for offset, vector in enumerate(((30, 40), (33, 44), (99, 99), (100, 100), (103, 104))):
        for second in range(0, 60, 10):
            if (offset, second) != (2, 20):
                rows.append(fmi_sample(start + offset * MINUTE + timedelta(seconds=second), *vector))
    return ''.join(rows).encode()


def usgs_reference_file(end):
    start = end - REFERENCE_HISTORY_MINUTES * MINUTE
    rows = []
    for index in range(REFERENCE_HISTORY_MINUTES + 1):
        stamp = start + index * MINUTE
        north = 17565 + (index == REFERENCE_HISTORY_MINUTES)
        rows.append(f'{stamp:%Y-%m-%d %H:%M:%S}.000 {stamp:%j} {north:.2f} 4430.92 99999.00 99999.00\n')
    return ''.join(rows).encode()


def ign_file(time):
    result = BytesIO()
    with ZipFile(result, 'w') as archive:
        rows = [(time - offset * MINUTE, north, east) for offset, north, east in ((3, 6, 8), (2, 99999, 1), (1, 0, 0), (0, 3, 4))]
        for day in {stamp.date() for stamp, _, _ in rows}:
            body = ''.join(f'{stamp:%Y-%m-%d %H:%M:%S}.000 {stamp:%j} {north} {east} 45000 50000\r\n'
                           for stamp, north, east in rows if stamp.date() == day)
            archive.writestr(f'spt{day:%Y%m%d}vmin.min', body)
    return result.getvalue()


def test_variations_require_adjacent_complete_measurements():
    start = datetime(2026, 11, 29, 0, tzinfo=UTC)
    fmi = minute_variations(fmi_minutes(fmi_file(start)))
    assert [(p.time, p.nt_per_min) for p in fmi] == [(start + 2 * MINUTE, 5), (start + 5 * MINUTE, 5)]
    ign = minute_variations(ign_minutes(ign_file(start), ((start - MINUTE).date(), start.date())))
    assert [(p.time, p.nt_per_min) for p in ign] == [(start, 5)]


def test_expiring_a_reading_preserves_the_series_and_rolling_peak():
    start = datetime(2026, 11, 29, 0, tzinfo=UTC)
    points = minute_variations(fmi_minutes(fmi_file(start)))
    recent = station_variation(FMI_STATIONS[0], points, start + 6 * MINUTE)
    stale = station_variation(FMI_STATIONS[0], points, start + 20 * MINUTE)
    outside = station_variation(FMI_STATIONS[0], points, start + 36 * MINUTE)
    assert recent.status == 'fresh' and recent.current_nt_per_min == 5
    assert stale.status == 'stale' and stale.current_nt_per_min is None
    assert stale.observed_at == stale.peak_30m_at == recent.observed_at
    assert stale.series == recent.series
    assert outside.peak_30m_nt_per_min is None and outside.peak_30m_at is None


def test_reference_line_projects_the_causal_eastward_field_and_requires_complete_history():
    start = datetime(2026, 11, 29, 0, tzinfo=UTC)
    end = start + REFERENCE_HISTORY_MINUTES * MINUTE
    minutes = {start + index * MINUTE: (30.0, 40.0) for index in range(REFERENCE_HISTORY_MINUTES)}
    minutes[end] = (31.0, 40.0)
    assert reference_fields(dict(list(minutes.items())[:-1])) == []
    fields = reference_fields(minutes)
    assert len(fields) == 1 and fields[0].time == end
    # The analytic response to the last minute's 1 nT northward ramp.
    value = -0.00073806337564208
    assert fields[0].eastward_v_per_km == pytest.approx(value)
    line = reference_line(fields, end, end + MINUTE)
    assert line.status == 'fresh' and line.eastward_field_v_per_km == pytest.approx(round(value, 6))
    assert line.induced_voltage_v == 0.0738 and line.current_a == 0.0148
    assert line.peak_30m_at == end and line.peak_30m_current_a == line.current_a

    minutes[end + MINUTE] = (31.0, 40.0)
    next_fields = reference_fields(minutes)
    assert next_fields[0] == fields[0]
    assert next_fields[1].eastward_v_per_km == pytest.approx(value * (2**0.5 - 1))

    del minutes[end + MINUTE]
    minutes[end + 2 * MINUTE] = (40.0, 40.0)
    assert reference_fields(minutes) == fields
    delayed = reference_line(fields, end + 2 * MINUTE, end + 2 * MINUTE)
    assert delayed.status == 'stale' and delayed.current_a is None and delayed.series == line.series
    assert reference_line(fields, end, end + 31 * MINUTE).peak_30m_current_a is None

    minutes[end] = (30.0, 41.0)
    assert reference_fields(minutes)[0].eastward_v_per_km == 0


def test_reference_baseline_retains_observed_induction_and_expires():
    end = datetime(2026, 11, 29, 12, tzinfo=UTC)
    minutes = {end - offset * MINUTE: (30.0, 40.0) for offset in range(1, REFERENCE_HISTORY_MINUTES + 1)}
    minutes[end] = (31.0, 40.0)
    fields = reference_fields(minutes)
    baseline = baseline_reference_fields(minutes, end)
    assert len(baseline) == REFERENCE_PROJECTION_MINUTES
    assert baseline[-1].time == end + 30 * MINUTE
    assert baseline[0].eastward_v_per_km == pytest.approx(fields[0].eastward_v_per_km * (2**0.5 - 1))
    assert fields[0].eastward_v_per_km < baseline[0].eastward_v_per_km < baseline[-1].eastward_v_per_km < 0

    line = reference_line(fields, end, end + MINUTE, baseline)
    assert len(line.series) == 1
    assert line.current_projection[0].time == end + 2 * MINUTE
    assert line.current_projection[0].current_a == 0.0047
    assert line.projection_expires_at == end + 10 * MINUTE
    assert not reference_line(fields, end, end + 11 * MINUTE, baseline).current_projection
    assert not reference_line(fields, end + MINUTE, end + MINUTE, baseline).current_projection

    del minutes[end - 200 * MINUTE]
    assert not baseline_reference_fields(minutes, end)


def test_public_and_authenticated_snapshots_share_cache_when_one_station_fails(monkeypatch, database_with_permissions):
    application = create_app()
    now = datetime(2026, 1, 19, 19, 38, tzinfo=UTC)

    class ReplayClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr('dashboard.services.gic.datetime', ReplayClock)
    start = now - 5 * MINUTE
    calls = []
    forecast_issue = now.replace(minute=0)
    hour_in_progress = now.replace(hour=now.hour // 3 * 3, minute=0)
    monkeypatch.setenv('FORECASTS_URL', 'http://prophet.test')
    monkeypatch.setenv('FORECASTS_SERVICE_TOKEN', 'forecasts-test')

    def forecast_response(request):
        assert request.url.path == '/internal/v1/public-forecasts/geomagnetic-activity'
        assert request.headers['authorization'] == 'Bearer forecasts-test'
        valid = hour_in_progress + timedelta(hours=2)
        return httpx.Response(200, json={
            'target': 'geomagnetic-activity', 'issue_time': forecast_issue.isoformat(),
            'predictions': [{'valid_time': valid.isoformat(), 'variables': {'kp': {'binary': [
                {'threshold': cutoff, 'probability': 1.0, 'operator': 'gte'} for cutoff in (4, 5, 6)
            ]}}}],
        })

    async def session_user():
        return SimpleNamespace(id=1)

    def respond(request):
        assert 'authorization' not in request.headers
        calls.append(request)
        if request.url.host == 'www.ign.es':
            assert request.method == 'POST'
            fields = parse_qs(request.content.decode())
            assert fields['_IGNGMTObservatorios_WAR_IGNGMTObservatoriosportlet_definitivos'] == ['false']
            return httpx.Response(200, content=ign_file(now - MINUTE))
        if '/KEV/' in request.url.path:
            raise httpx.ConnectError('offline', request=request)
        if request.url.host == 'geomag.usgs.gov':
            params = request.url.params
            assert request.url.path == '/ws/data/' and params['id'] == 'NEW'
            assert (params['elements'], params['type'], params['sampling_period']) == ('X,Y', 'adjusted', '60')
            assert params['format'] == 'iaga2002'
            return httpx.Response(200, content=usgs_reference_file(now - MINUTE))
        return httpx.Response(200, content=fmi_file(start))

    application.dependency_overrides[get_request_db_session] = database_with_permissions('drag_risk.access')
    path = '/api/v1/dashboard/risk/gic'

    async def verify_snapshot():
        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url='http://test') as client,
            httpx.AsyncClient(transport=httpx.MockTransport(respond)) as upstream,
            httpx.AsyncClient(transport=httpx.MockTransport(forecast_response)) as forecasts,
        ):
            application.state.magnetometer_monitor = MagnetometerMonitor(upstream)
            application.state.monitoring_client = forecasts
            assert (await client.get(path)).status_code == 401
            assert not calls
            public = await client.get('/api/v1/risk/gic')
            assert public.status_code == 200
            assert public.headers['Cache-Control'] == 'no-store'
            public_body = public.json()
            assert public_body['success'] is True and public_body['error'] is None
            assert set(public_body['data']) == {'generated_at', 'stations', 'reference_line', 'outlook'}
            outlook = public_body['data']['outlook']
            assert outlook['status'] == 'partial'
            assert outlook['thresholdA'] == 1
            assert datetime.fromisoformat(outlook['rows'][0]['start']) == hour_in_progress
            assert outlook['peak'] == outlook['rows'][0]
            assert outlook['peak']['probability'] == pytest.approx(0.41700711)
            public_refresh_requests = len(calls)
            application.dependency_overrides[current_user] = session_user
            assert (await client.get(path)).status_code == 403
            application.dependency_overrides[get_request_db_session] = database_with_permissions('gic_risk.access')
            response = await client.get(path)
            assert response.status_code == 200
            assert response.headers['Cache-Control'] == 'no-store'
            body = response.json()
            assert body['success'] is True and body['error'] is None
            assert body['data']['stations'] == public_body['data']['stations']
            rows = {row['code']: row for row in body['data']['stations']}
            assert rows['KEV']['status'] == 'unavailable' and not rows['KEV']['series']
            assert rows['TAR']['country'] == 'Estonia' and rows['TAR']['current_nt_per_min'] == 5
            assert rows['SPT']['country'] == 'Spain' and rows['SPT']['current_nt_per_min'] == 5
            line = body['data']['reference_line']
            public_line = public_body['data']['reference_line']
            assert {k: v for k, v in line.items() if k != 'current_projection'} == {
                k: v for k, v in public_line.items() if k != 'current_projection'
            }
            assert rows['NEW']['country'] == 'United States' and rows['NEW']['current_nt_per_min'] == 1
            assert line['station_code'] == 'NEW' and line['location'] == 'Western Montana, USA'
            assert line['status'] == 'fresh'
            assert line['current_a'] == line['peak_30m_current_a'] == 0.0148
            assert len(line['series']) == 1 and line['series'][0]['current_a'] == line['current_a']
            for snapshot in (body['data'], public_body['data']):
                projection = snapshot['reference_line']['current_projection']
                assert datetime.fromisoformat(projection[-1]['time']) == now + 29 * MINUTE
                generated_at = datetime.fromisoformat(snapshot['generated_at'])
                assert all(datetime.fromisoformat(point['time']) > generated_at for point in projection)
                assert projection[-1]['current_a'] == 0.0013
            assert (await client.get(path)).status_code == 200
            assert len(calls) == public_refresh_requests == len(rows)

    asyncio.run(verify_snapshot())
