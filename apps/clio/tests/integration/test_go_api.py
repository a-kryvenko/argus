import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import psycopg
import pytest
from clio.contracts import DIRECTORY
from jsonschema import Draft202012Validator, FormatChecker
from psycopg.types.json import Jsonb

from tests.support.clio import clio_server, migrate_clio

LATEST = '/internal/v1/observations/latest'
HISTORY = '/internal/v1/observations/history'
OPERATIONAL = '/internal/v1/observations/operational'
FILES = '/internal/v1/files'
EVENTS = '/internal/v1/observations/solar-wind-events/inputs'
TOKEN = 'test-token'


def load_contracts():
    return {
        route: Draft202012Validator(
            json.loads((DIRECTORY / f'{name}.json').read_text()), format_checker=FormatChecker(),
        )
        for route, name in {
            FILES: 'files', EVENTS: 'solar-wind-events', HISTORY: 'history',
            LATEST: 'latest', OPERATIONAL: 'operational', 'error': 'error',
        }.items()
    }


@pytest.fixture
def go_api(database, project_config, tmp_path):
    _, urls, environment = database
    if shutil.which('go') is None:
        pytest.skip('Go is required')
    # The API must start without reading other services' configuration.
    (tmp_path / 'configs/project.yaml').write_text('prophet: {external: ${PROPHET_ONLY_VALUE}}')
    environment.update(OBSERVATIONS_SERVICE_TOKEN=TOKEN)
    with clio_server(tmp_path, environment) as base_url:
        yield base_url, urls['clio'], environment


def test_go_api_contract(go_api):
    base_url, dsn, environment = go_api
    now = datetime(2026, 11, 24, 12, tzinfo=UTC)
    recent = now + timedelta(minutes=1, microseconds=120000)
    headers = {'Authorization': f'Bearer {TOKEN}'}
    contracts = load_contracts()

    with httpx.Client(base_url=base_url, trust_env=False) as client:
        def check(path, status, **kwargs):
            before = datetime.now(UTC)
            response = client.get(path, **kwargs)
            assert response.status_code == status, response.text
            body = response.json()
            expect_no_store = status == 200 and not path.startswith('/health/')
            assert response.headers.get('cache-control') == ('no-store' if expect_no_store else None)
            if status == 200:
                if path in contracts:
                    contracts[path].validate(body)
                if path == EVENTS:
                    assert before <= datetime.fromisoformat(body.pop('read_at')) <= datetime.now(UTC)
                elif path.startswith('/health/'):
                    assert body == {'service': 'clio', 'status': 'ok'}
                else:
                    assert body.keys() == {'success', 'data', 'error'}
                    assert body['success'] is True and body['error'] is None
            else:
                contracts['error'].validate(body)
                assert body['success'] is False
                assert body['error']['code'] == ('NOT_READY' if status == 503 else 'HTTP_ERROR')
                assert body['error']['message']
            return body

        check('/health/ready', 503)
        check(LATEST, 503, headers=headers)
        for path in (HISTORY, OPERATIONAL, FILES, EVENTS):
            check(path, 401)
        check(EVENTS, 503, headers=headers)

        migrate_clio(sys.executable, environment)

        with psycopg.connect(dsn, autocommit=True) as connection:
            check('/health/ready', 200)
            assert check(LATEST, 200, headers=headers)['data'] == {'samples': {}}
            add_raw(connection, [
                ('wind.v', 'swpc.rtsw.plasma', now, '400.5'), ('wind.v', 'swpc.rtsw.plasma', recent, '', 'bad'),
                ('wind.bz', 'swpc.rtsw.mag', now, '-3.75'), ('geo.dst', 'swpc.dst.1h', now, '-12.5'),
                # Priority decides within a native slot, not the later timestamp.
                ('solar.f107', 'celestrak.f107', now, '109.8'), ('solar.f107', 'swpc.f107', recent, '112.3'),
                ('geo.kp', 'swpc.kp.3h', recent, '10.0'), ('geo.ap', 'swpc.kp.3h', recent, '2.9'),
                ('wind.n', 'swpc.rtsw.plasma', recent, 'inf'), ('wind.t', 'swpc.rtsw.plasma', recent, '-9999', 'bad'),
                ('solar.s10.81mean', 'set.solfsmy', recent, '110.25'),
                ('wind.bt', 'swpc.rtsw.mag', recent, '-1.0'),
                ('proton.10mev', 'swpc.goes.protons.primary', now, '0.0'),
                ('proton.10mev', 'swpc.goes.protons.secondary', now, '1.0'),
                ('proton.100mev', 'swpc.goes.protons.primary', now, '9.0', 'bad'),
                ('proton.100mev', 'swpc.goes.protons.secondary', now, '3.0', 'good', 'GOES-19'),
            ])
            check(LATEST, 401)
            check(LATEST, 401, headers={'Authorization': 'Basic test-token'})
            check(LATEST + '?metrics=invalid', 422, headers=headers)
            check(LATEST + '?metrics=v;bz', 422, headers=headers)
            check(LATEST + '?metrics=invalid&metrics=bz,%20v,bz', 200, headers=headers)
            data = check(LATEST, 200, headers=headers)['data']
            assert data.keys() == {'samples'}
            samples = data['samples']
            assert {metric: point['value'] for metric, point in samples.items()} == {
                'bz': -3.75, 'dst': -12.5, 'f10_7': 109.8, 'kp': None, 'ap': 2.9,
                'n': None, 't': None, 's10_81mean': 110.25, 'bt': None, 'v': None,
                'proton_10mev': 0.0, 'proton_100mev': 3.0,
            }
            assert type(samples['dst']['value']) is float
            received = '2026-11-24T12:02:00Z'
            assert {metric: samples[metric] for metric in ('f10_7', 'v', 't', 'proton_100mev')} == {
                'f10_7': {'observed_at': '2026-11-24T12:00:00Z', 'value': 109.8,
                          'source_product': 'celestrak.f107', 'received_at': received},
                'v': {'observed_at': '2026-11-24T12:01:00.12Z', 'value': None, 'quality': 'missing',
                      'source_product': 'swpc.rtsw_plasma', 'received_at': received},
                't': {'observed_at': '2026-11-24T12:01:00.12Z', 'value': None, 'quality': 'flagged',
                      'source_product': 'swpc.rtsw_plasma', 'received_at': received},
                'proton_100mev': {'observed_at': '2026-11-24T12:00:00Z', 'value': 3.0, 'spacecraft': 'GOES-19',
                                  'source_product': 'goes.protons_secondary', 'received_at': received},
            }
            check_latest_hourly_fallback(check, connection, now, headers)
            check_history(check, connection, now, headers)
            check_operational(check, connection, headers)
            check_file_routes(check, connection, now, headers)
            check_events(check, connection, now, headers)


def add_raw(connection, rows, received=datetime(2026, 11, 24, 12, 2, tzinfo=UTC)):
    with connection.cursor() as cursor:
        cursor.executemany('''INSERT INTO clio.raw_observations
            (metric, source, observed_at, value, quality, spacecraft, received_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)''',
                           [(*row, *('good', None)[len(row) - 4:], received) for row in rows])


def add_hour(connection, at, values):
    with connection.cursor() as cursor:
        cursor.executemany('INSERT INTO clio.observations (observed_at, metric, value) VALUES (%s, %s, %s)',
                           [(at, metric, value) for metric, value in values.items()])


def check_latest_hourly_fallback(check, connection, now, headers):
    """Raw samples win while they exist; a silent feed uses its last stored hour."""
    add_hour(connection, now, {'xrs.a': '1e-07', 'geo.dst': '-99'})
    samples = check(LATEST, 200, headers=headers, params={'metrics': 'dst,xrs_a'})['data']['samples']
    assert samples['dst']['value'] == -12.5
    assert samples['xrs_a'] == {'observed_at': '2026-11-24T12:00:00Z', 'value': 1e-07}
    connection.execute('TRUNCATE clio.observations')


def check_history(check, connection, now, headers):
    start = now - timedelta(hours=2)
    end = start + timedelta(hours=2)
    params = {'from': start.isoformat(), 'to': end.isoformat(), 'metrics': 'bz,v,ap,bt'}
    check(HISTORY, 422, headers=headers)
    check(HISTORY, 422, headers=headers, params={**params, 'from': params['to']})
    add_raw(connection, [('wind.v', 'swpc.rtsw.plasma', start, '200')])
    assert check(HISTORY, 200, headers=headers, params=params)['data'] == {'interval': '1h', 'points': []}
    hour = {'wind.bx': '-3.0', 'wind.by': '4.0', 'wind.bz': '0.0', 'wind.bt': '99', 'wind.v': '400.5',
            'wind.n': '1.0', 'wind.t': '3000.0', 'geo.dst': '-12.5'}
    # Slow indices predate the requested range and carry forward within their limits.
    add_hour(connection, start - timedelta(hours=1), {'geo.kp': '1.9', 'geo.ap': '2.9'})
    add_hour(connection, start - timedelta(hours=40), {'solar.f107': '110.0'})
    for offset, basis in enumerate(('l1', 'near_earth', 'legacy')):
        add_hour(connection, start + timedelta(hours=offset), {**hour, 'wind.basis': basis})

    expected = [
        {'time': (start + timedelta(hours=offset)).isoformat().replace('+00:00', 'Z'),
         'bz': 0., 'v': 400.5, 'ap': 2.9, 'bt': 5., 'wind_time_basis': basis}
        for offset, basis in enumerate(('l1', 'near_earth'))
    ]
    assert check(HISTORY, 200, headers=headers, params=params)['data'] == {
        'interval': '1h', 'points': expected,
    }
    default = check(HISTORY, 200, headers=headers, params={
        'from': start.isoformat(), 'to': end.isoformat(),
    })['data']['points']
    assert default == [
        {**row, 'bx': -3.0, 'by': 4.0, 'n': 1.0, 't': 3000.0,
         'kp': 1.9, 'dst': -12.5, 'f10_7': 110.0}
        for row in expected
    ]
    field_only = check(HISTORY, 200, headers=headers, params={
        'from': end.isoformat(), 'to': (end + timedelta(hours=1)).isoformat(), 'metrics': 'bt',
    })['data']['points']
    assert field_only == [{'time': end.strftime('%Y-%m-%dT%H:%M:%SZ'), 'bt': 5.0, 'wind_time_basis': 'legacy'}]

    expired = check(HISTORY, 200, headers=headers, params={
        'from': end.isoformat(), 'to': (end + timedelta(hours=1)).isoformat(), 'metrics': 'kp,ap,f10_7',
    })['data']['points'][0]
    assert (expired['kp'], expired['ap'], expired['f10_7']) == (None, None, 110.0)

    connection.execute("UPDATE clio.observations SET value = '1e200' WHERE observed_at = %s AND metric = 'wind.bx'", [start])
    stored = check(HISTORY, 200, headers=headers, params=params)['data']['points'][0]
    assert stored['bt'] is None

    # Model inputs appear only on request.
    add_hour(connection, start, {'goes.euv.256': '0.0002', 'goes.xray.background': '3e-07'})
    goes = check(HISTORY, 200, headers=headers, params={
        **params, 'metrics': 'goes_euv_256,goes_xray_background'})['data']['points']
    assert (goes[0]['time'], goes[0]['goes_euv_256'], goes[0]['goes_xray_background']) == (
        start.strftime('%Y-%m-%dT%H:%M:%SZ'), 0.0002, 3e-07)
    assert all(row['goes_euv_256'] is None and row['goes_xray_background'] is None for row in goes[1:])
    default = check(HISTORY, 200, headers=headers, params={'from': params['from'], 'to': params['to']})
    assert not any(name.startswith('goes_') for row in default['data']['points'] for name in row)


def check_operational(check, connection: psycopg.Connection, headers: dict[str, str]) -> None:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    old = now - timedelta(minutes=200)
    first = now - timedelta(minutes=3)
    recent = now - timedelta(minutes=1)
    add_raw(connection, [
        ('wind.v', 'swpc.rtsw.plasma', old, '400', 'good', 'DSCOVR'),
        # Minutes before a spacecraft switch are withheld from every wind series.
        ('wind.v', 'swpc.rtsw.plasma', first - timedelta(minutes=1), '700', 'good', 'ACE'),
        ('wind.bz', 'swpc.rtsw.mag', first, '8', 'good', 'ACE'),
        ('wind.v', 'swpc.rtsw.plasma', first, '410.5', 'good', 'DSCOVR'),
        ('wind.v', 'swpc.rtsw.plasma', recent, '-1', 'bad', 'DSCOVR'),
        ('wind.bz', 'swpc.rtsw.mag', recent, '1', 'good', 'DSCOVR'),
        ('geo.kp', 'swpc.kp.1m', recent, '2.67'),
        ('xrs.a', 'swpc.goes.xrs', recent, '0.000001', 'good', 'GOES18'),
    ], received=now)
    add_hour(connection, now.replace(minute=0) - timedelta(hours=1), {'wind.v': '900'})

    def stamp(value: datetime) -> str:
        return value.isoformat().replace('+00:00', 'Z')

    data = check(OPERATIONAL, 200, headers=headers,
                 params={'metrics': 'v,bx,bz,kp,xrs_a', 'max_age_minutes': 180})['data']
    series = {'resolution_seconds': 60, 'aggregation': 'source', 'time_basis': 'measurement'}
    latest = {'observed_at': stamp(recent), 'received_at': stamp(now)}
    plasma = {'source_product': 'swpc.rtsw_plasma', 'spacecraft': 'DSCOVR'}
    assert data == {
        'v': {**series, 'points': [
            {**latest, **plasma, 'observed_at': stamp(first), 'value': 410.5},
            {**latest, **plasma, 'value': None, 'quality': 'flagged'},
        ]},
        'bx': {**series, 'points': []},
        'bz': {**series, 'points': [
            {**latest, 'value': 1.0, 'source_product': 'swpc.rtsw_mag', 'spacecraft': 'DSCOVR'},
        ]},
        'kp': {**series, 'resolution_seconds': 10800, 'points': [
            {**latest, 'value': 2.67, 'source_product': 'swpc.kp_1m'},
        ]},
        'xrs_a': {**series, 'points': [
            {**latest, 'value': 0.000001, 'source_product': 'goes.xrs', 'spacecraft': 'GOES18'},
        ]},
    }
    default = check(OPERATIONAL, 200, headers=headers)['data']
    assert set(default) == {
        'bx', 'by', 'bz', 'bt', 'v', 'n', 't', 'kp', 'dst', 'ap', 'f10_7', 's10', 'm10', 'y10',
        'f10_7_81mean', 's10_81mean', 'm10_81mean', 'y10_81mean', 'xrs_a', 'xrs_b', 'proton_10mev', 'proton_100mev',
    }
    assert [point['observed_at'] for point in default['v']['points']] == [stamp(old), stamp(first), stamp(recent)]


def add_file(connection, at, key, bucket='argus-test'):
    file_id = uuid4()
    connection.execute('INSERT INTO clio.files (id, timestamp, bucket, key) VALUES (%s, %s, %s, %s)',
                       (file_id, at + timedelta(seconds=1), bucket, key))
    return file_id


def add_file_observation(connection, observation, at, key, *, product='test', state='ready', details=None,
                         bucket='argus-test'):
    file_id = add_file(connection, at, key, bucket)
    connection.execute('''INSERT INTO clio.file_observation
        (id, observation, observed_at, source_product, state, file_id, sha256, details)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)''',
                       (uuid4(), observation, at, product, state, file_id, 'a'*64, Jsonb(details)))
    return file_id


def check_file_routes(check, connection, now, headers):
    params = {'observation': 'gong', 'start': now.isoformat(), 'end': (now + timedelta(hours=1)).isoformat()}
    check(FILES, 422, headers=headers)
    check(FILES, 422, headers=headers, params={**params, 'start': params['end']})
    assert (check(FILES, 200, headers=headers, params=params))['data'] == []

    def add_hourly_file(metric, at, key, **options):
        file_id = add_file_observation(connection, metric, at, key, **options)
        add_hour(connection, at.replace(minute=0), {metric: str(file_id)})
        return file_id

    at = now + timedelta(minutes=4)
    file_id = add_hourly_file('gong.zqs', at, 'gong/hour', product='swpc.gong.zqs',
                              details={'source_metadata': 'irrelevant'})
    # Originals that no hour references stay internal, as do unfinished uploads.
    add_file_observation(connection, 'gong.zqs', now, 'gong/unreferenced')
    add_hourly_file('gong.zqs', now + timedelta(hours=1), 'gong/excluded-end')
    add_hourly_file('gong.zqs', now + timedelta(hours=2), 'gong/uploading', state='uploading')
    assert check(FILES, 200, headers=headers, params=params)['data'] == [{
        'observation': 'gong', 'observed_at': '2026-11-24T12:04:00Z',
        'sha256': 'a'*64, 'source_product': 'swpc.gong.zqs',
        'file': {'id': str(file_id), 'timestamp': '2026-11-24T12:04:01Z',
                 'bucket': 'argus-test', 'key': 'gong/hour'},
    }]
    assert check(FILES, 200, headers=headers, params={**params, 'observation': 'other'})['data'] == []

    add_hourly_file('sdo.aia.171.nrt', now, 'sdo/171')
    latest = check(FILES, 200, headers=headers,
                   params={'observation': 'gong,unknown, aia_171_nrt,gong'})['data']
    assert [(row['observation'], row['file']['key']) for row in latest] == [
        ('aia_171_nrt', 'sdo/171'), ('gong', 'gong/excluded-end')]


def check_events(check, connection, now, headers):
    empty = check(EVENTS, 200, headers=headers)
    assert empty == {'schema_version': 5, 'polls': []}
    file_id = add_file(connection, now, 'donki/poll')
    connection.execute('''INSERT INTO clio.raw_snapshots
        (source, changed_at, received_at, file_id, checksum)
        VALUES ('nasa.donki.cme', %s, %s, %s, %s),
               ('other.source', %s, %s, %s, %s)''',
        (now, now, file_id, 'a'*64, now, now, file_id, 'b'*64))
    data = check(EVENTS, 200, headers=headers)
    poll, = data['polls']
    assert 'poll_id' not in poll
    assert poll['sha256'] == 'a'*64 and poll['endpoint'] == 'CME'
    assert poll['file']['id'] == str(file_id)
    files = check(FILES, 200, headers=headers, params={'observation': 'donki.CME'})['data']
    assert [row['file']['key'] for row in files] == ['donki/poll']
    assert poll['file'] == files[0]['file']
    connection.execute("UPDATE clio.raw_snapshots SET checksum = 'invalid' WHERE source = 'nasa.donki.cme'")
    check(EVENTS, 503, headers=headers)
