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
SDO = '/internal/v1/observations/sdo'
EVENTS = '/internal/v1/observations/solar-wind-events/inputs'
TOKEN = 'test-token'
PUBLIC_BASE = 'https://media.example.test/bucket/'
CUSTOM_PUBLIC_BUCKET = 'test-public-images'


def load_contracts():
    return {
        route: Draft202012Validator(
            json.loads((DIRECTORY / f'{name}.json').read_text()), format_checker=FormatChecker(),
        )
        for route, name in {
            FILES: 'files', EVENTS: 'solar-wind-events', SDO: 'sdo', HISTORY: 'history',
            LATEST: 'latest', OPERATIONAL: 'operational', 'error': 'error',
        }.items()
    }


@pytest.fixture
def go_api(database, project_config, tmp_path, request):
    _, urls, environment = database
    if shutil.which('go') is None:
        pytest.skip('Go is required')
    if getattr(request, 'param', None):
        (tmp_path / 'configs/project.yaml').write_text('prophet: {external: ${PROPHET_ONLY_VALUE}}')
    environment.update(
        OBSERVATIONS_SERVICE_TOKEN=TOKEN, S3_PUBLIC_BASE_URL=PUBLIC_BASE,
        S3_PUBLIC_BUCKET=getattr(request, 'param', 'argus-public'),
    )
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
        for path in (HISTORY, OPERATIONAL, FILES, SDO, EVENTS):
            check(path, 401)
        check(SDO, 503, headers=headers)
        check(EVENTS, 503, headers=headers)

        migrate_clio(sys.executable, environment)

        with psycopg.connect(dsn, autocommit=True) as connection:
            check('/health/ready', 200)
            assert check(LATEST, 200, headers=headers)['data'] == {'samples': {}}
            with connection.cursor() as cursor:
                cursor.executemany(
                    'INSERT INTO clio.measurement (metric, observed_at, value, source_product) VALUES (%s, %s, %s, %s)',
                    [
                        ('v', now, 400.5, 'swpc.rtsw_plasma'), ('v', recent, None, 'swpc.rtsw_plasma'),
                        ('v', now + timedelta(hours=1), 999, 'omni.hourly'),
                        ('bz', now, -3.75, 'swpc.rtsw_mag'), ('dst', now, -12.5, 'swpc.dst'),
                        ('f10_7', now, 109.8, 'celestrak.f107'), ('f10_7', recent, 112.3, 'swpc.f107'),
                        ('kp', recent, 10.0, 'swpc.kp'), ('ap', recent, 2.9, 'swpc.kp'),
                        ('n', recent, float('inf'), 'swpc.rtsw_plasma'), ('t', recent, float('nan'), 'swpc.rtsw_plasma'),
                        ('s10', recent, 100.0, None), ('s10_81mean', recent, 110.25, 'solfsmy.means'),
                        ('bt', recent, -1.0, 'swpc.rtsw_mag'),
                        ('proton_10mev', now, 0.0, 'goes.protons'), ('proton_10mev', now, 1.0, 'goes.protons_secondary'),
                    ],
                )
            check(LATEST, 401)
            check(LATEST, 401, headers={'Authorization': 'Basic test-token'})
            check(LATEST + '?metrics=invalid', 422, headers=headers)
            check(LATEST + '?metrics=v;bz', 422, headers=headers)
            check(LATEST + '?metrics=invalid&metrics=bz,%20v,bz', 200, headers=headers)
            data = check(LATEST, 200, headers=headers)['data']
            assert data.keys() == {'samples'}
            samples = data['samples']
            assert {metric: point['value'] for metric, point in samples.items()} == {
                'bz': -3.75, 'dst': -12.5, 'f10_7': 112.3, 'kp': None, 'ap': 2.9,
                'n': None, 't': None, 's10': 100.0, 's10_81mean': 110.25, 'bt': None, 'v': 999.0,
                'proton_10mev': 1.0,
            }
            assert type(samples['dst']['value']) is float
            assert {metric: samples[metric] for metric in ('f10_7', 'v', 's10')} == {
                'f10_7': {'observed_at': '2026-11-24T12:01:00.12Z', 'value': 112.3, 'source_product': 'swpc.f107'},
                'v': {'observed_at': '2026-11-24T13:00:00Z', 'value': 999.0, 'source_product': 'omni.hourly'},
                's10': {'observed_at': '2026-11-24T12:01:00.12Z', 'value': 100.0},
            }
            check_latest_future_observation(check, connection, headers)
            check_latest_model_means(check, connection, now, headers)
            check_history(check, connection, now, headers)
            check_operational(check, connection, headers)
            check_file_routes(check, connection, now, headers)
            check_events(check, connection, now, headers)


def check_latest_future_observation(check, connection: psycopg.Connection, headers: dict[str, str]) -> None:
    earlier = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) + timedelta(hours=2)
    newer = earlier + timedelta(hours=1)
    with connection.cursor() as cursor:
        cursor.executemany('''INSERT INTO clio.measurement (metric, observed_at, value, source_product)
            VALUES ('dst', %s, %s, 'swpc.dst')''', [(earlier, -15.0), (newer, -16.0)])

    latest = check(LATEST, 200, headers=headers, params={'metrics': 'dst'})['data']['samples']
    assert latest == {'dst': {
        'observed_at': newer.strftime('%Y-%m-%dT%H:%M:%SZ'), 'value': -16.0, 'source_product': 'swpc.dst',
    }}


def check_latest_model_means(check, connection, now, headers):
    observed_at = now + timedelta(hours=1)
    connection.execute('''INSERT INTO clio.measurement (metric, observed_at, value, source_product)
        VALUES ('s10_81mean', %s, 111.5, 'solfsmy.means_archive')''', [observed_at])
    samples = check(LATEST, 200, headers=headers, params={'metrics': 's10_81mean'})['data']['samples']
    assert samples == {'s10_81mean': {
        'observed_at': observed_at.isoformat().replace('+00:00', 'Z'),
        'value': 111.5, 'source_product': 'solfsmy.means_archive',
    }}


def check_history(check, connection, now, headers):
    start = now - timedelta(hours=2)
    end = start + timedelta(hours=2)
    params = {'from': start.isoformat(), 'to': end.isoformat(), 'metrics': 'bz,v,ap,bt'}
    check(HISTORY, 422, headers=headers)
    check(HISTORY, 422, headers=headers, params={**params, 'from': params['to']})
    with connection.cursor() as cursor:
        cursor.executemany('''INSERT INTO clio.measurement (metric, observed_at, value, source_product)
            VALUES (%s, %s, %s, %s)''', [
            ('v', start, 200, 'swpc.rtsw_plasma'),
            ('v', start + timedelta(minutes=1), 500, 'swpc.rtsw_plasma'),
        ])
    assert check(HISTORY, 200, headers=headers, params=params)['data'] == {'interval': '1h', 'points': []}
    with connection.cursor() as cursor:
        cursor.executemany('''INSERT INTO clio.normalized_observation
            (observed_at, bx, by, bz, v, n, t, kp, dst, ap, f10_7, wind_time_basis)
            VALUES (%s, -3.0, 4.0, 0.0, 400.5, 1.0, 3000.0, 1.9, -12.5, 2.9, 110.0, %s)
        ''', [(start, 'l1'), (start + timedelta(hours=1), 'near_earth'), (end, None)])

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

    connection.execute('UPDATE clio.normalized_observation SET bx = 1e200, v = -1 WHERE observed_at = %s', [start])
    stored = check(HISTORY, 200, headers=headers, params=params)['data']['points'][0]
    assert stored['bt'] is None
    assert stored['v'] == -1


def check_operational(check, connection: psycopg.Connection, headers: dict[str, str]) -> None:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    old = now - timedelta(minutes=200)
    first = now - timedelta(minutes=3)
    archived = now - timedelta(minutes=2)
    recent = now - timedelta(minutes=1)
    future = now + timedelta(hours=1)
    received = first + timedelta(seconds=40)
    kp_at = now.replace(hour=now.hour // 3 * 3, minute=0) + timedelta(hours=3)
    normalized_at = now.replace(minute=0) - timedelta(hours=1)
    with connection.cursor() as cursor:
        cursor.executemany('''INSERT INTO clio.measurement
            (metric, observed_at, value, source_product, received_at, quality, spacecraft)
            VALUES (%s, %s, %s, %s, %s, %s, %s)''', [
            ('v', recent, None, 'swpc.rtsw_plasma', None, 'flagged', 'DSCOVR'),
            ('v', first, 410.5, 'swpc.rtsw_plasma', received, None, 'DSCOVR'),
            ('v', old, 400, 'swpc.rtsw_plasma', None, None, None),
            ('v', future, 420, 'swpc.rtsw_plasma', None, None, None),
            ('v', archived, 430, 'omni.hourly', None, None, None),
            ('v', now, 435, None, None, None, None),
            ('bz', recent, 1, 'swpc.rtsw_mag', None, None, None),
            ('bz', recent, 2, 'omni.hourly', None, None, None),
            ('kp', kp_at, 2.67, 'swpc.kp', None, None, None),
            ('xrs_a', recent, 0.000001, 'goes.xrs', None, None, 'GOES18'),
        ])
    connection.execute('''INSERT INTO clio.normalized_observation
        (observed_at, bx, by, bz, v, n, t, kp, dst, ap, f10_7, wind_time_basis)
        VALUES (%s, -5, 1, 0, 900, 1, 3000, 2, -12, 3, 110, 'l1')''', [normalized_at])

    def stamp(value: datetime) -> str:
        return value.isoformat().replace('+00:00', 'Z')

    data = check(OPERATIONAL, 200, headers=headers,
                 params={'metrics': 'v,bx,bz,kp,xrs_a', 'max_age_minutes': 180})['data']
    series = {'resolution_seconds': 60, 'aggregation': 'source', 'time_basis': 'measurement'}
    assert data == {
        'v': {**series, 'points': [
            {'observed_at': stamp(first), 'value': 410.5, 'source_product': 'swpc.rtsw_plasma',
             'spacecraft': 'DSCOVR', 'received_at': stamp(received)},
            {'observed_at': stamp(archived), 'value': 430.0, 'source_product': 'omni.hourly'},
            {'observed_at': stamp(recent), 'value': None, 'source_product': 'swpc.rtsw_plasma',
             'spacecraft': 'DSCOVR', 'quality': 'flagged'},
            {'observed_at': stamp(now), 'value': 435.0},
            {'observed_at': stamp(future), 'value': 420.0, 'source_product': 'swpc.rtsw_plasma'},
        ]},
        'bx': {**series, 'points': []},
        'bz': {**series, 'points': [
            {'observed_at': stamp(recent), 'value': 1.0, 'source_product': 'swpc.rtsw_mag'},
            {'observed_at': stamp(recent), 'value': 2.0, 'source_product': 'omni.hourly'},
        ]},
        'kp': {**series, 'resolution_seconds': 10800, 'points': [
            {'observed_at': stamp(kp_at), 'value': 2.67, 'source_product': 'swpc.kp'},
        ]},
        'xrs_a': {**series, 'points': [
            {'observed_at': stamp(recent), 'value': 0.000001,
             'source_product': 'goes.xrs', 'spacecraft': 'GOES18'},
        ]},
    }
    default = check(OPERATIONAL, 200, headers=headers)['data']
    assert set(default) == {
        'bx', 'by', 'bz', 'bt', 'v', 'n', 't', 'kp', 'dst', 'ap', 'f10_7', 's10', 'm10', 'y10',
        'f10_7_81mean', 's10_81mean', 'm10_81mean', 'y10_81mean', 'xrs_a', 'xrs_b', 'proton_10mev', 'proton_100mev',
    }
    assert [point['observed_at'] for point in default['v']['points']] == [
        stamp(old), stamp(first), stamp(archived), stamp(recent), stamp(now), stamp(future),
    ]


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
    params = {'observation': 'goes', 'start': now.isoformat(), 'end': (now + timedelta(hours=1)).isoformat()}
    check(FILES, 422, headers=headers)
    check(FILES, 422, headers=headers, params={**params, 'start': params['end']})
    assert (check(FILES, 200, headers=headers, params=params))['data'] == []
    assert (check(SDO, 200, headers=headers))['data'] == {'images': []}
    add_file_observation(connection, 'goes', now, 'goes/z', product='goes.live')
    file_id = add_file_observation(connection, 'goes', now, 'goes/a', product='goes.live',
                                   details={'source_metadata': 'irrelevant'})
    add_file_observation(connection, 'goes', now, 'goes/uploading', state='uploading')
    add_file_observation(connection, 'goes', now, 'goes/deleting', state='deleting')
    add_file_observation(connection, 'goes', now + timedelta(hours=1), 'goes/excluded-end')
    data = (check(FILES, 200, headers=headers, params=params))['data']
    assert [row['file']['key'] for row in data] == ['goes/a', 'goes/z']
    assert data[0] == {
        'observation': 'goes', 'observed_at': '2026-11-24T12:00:00Z',
        'sha256': 'a'*64, 'source_product': 'goes.live',
        'file': {'id': str(file_id), 'timestamp': '2026-11-24T12:00:01Z',
                 'bucket': 'argus-test', 'key': 'goes/a'},
    }
    assert check(FILES, 200, headers=headers, params={**params, 'observation': 'other'})['data'] == []

    for channel, key in [('193', 'new/é +?@/original.jpg'), ('094', '094/original.jpg')]:
        add_file_observation(connection, 'aia_' + channel + '_browse', now, key, bucket='argus-public', details={
            'channel': channel, 'asset_id': f'2026112412_{channel}_' + 'a'*64,
            'captured_at': None, 'source_updated_at': '2026-11-24T14:00:00+01:00',
            'extra_files': [key.replace('original.jpg', '512.webp'), 'unrelated/1024.webp'],
        })
    add_file_observation(connection, 'aia_193_browse', now - timedelta(hours=1), 'old/original.jpg')
    images = (check(SDO, 200, headers=headers))['data']['images']
    assert [image['channel'] for image in images] == ['094', '193']
    assert images[1]['urls']['jpg.original'].endswith('/new/%C3%A9%20%2B%3F%40/original.jpg')
    assert set(images[1]['urls']) == {'jpg.original', 'webp.512'}
    assert images[1]['captured_at'] is None
    assert images[1]['source_updated_at'] == '2026-11-24T13:00:00Z'

    latest = check(FILES, 200, headers=headers,
                   params={'observation': 'goes,unknown, aia_193_browse,goes'})['data']
    assert [row['observation'] for row in latest] == ['aia_193_browse', 'goes']
    assert latest[0]['observed_at'] == now.isoformat().replace('+00:00', 'Z')
    assert latest[0]['source_updated_at'] == '2026-11-24T13:00:00Z'
    assert latest[0]['file']['timestamp'] == '2026-11-24T12:00:01Z'
    assert latest[1]['file']['key'] == 'goes/excluded-end'
    assert 'source_updated_at' not in latest[1]
    ranged_browse = check(FILES, 200, headers=headers,
                          params={**params, 'observation': 'aia_193_browse'})['data']
    assert ranged_browse == [{key: value for key, value in latest[0].items() if key != 'source_updated_at'}]

    add_file_observation(connection, 'aia_193_browse', now + timedelta(hours=1), 'bad/original.jpg',
                         bucket='argus-public',
                         details={'channel': '193', 'asset_id': 'invalid', 'captured_at': now.isoformat()})
    assert check(SDO, 200, headers=headers)['data']['images'] == images


def check_events(check, connection, now, headers):
    empty = check(EVENTS, 200, headers=headers)
    assert empty == {'schema_version': 2, 'polls': [], 'events': [], 'enlil_arrivals': [], 'latest_attempts': {}}
    poll_id = uuid4()
    stamp = now.isoformat()
    receipt = {'poll_id': str(poll_id), 'sha256': 'a'*64, 'received_at': stamp}
    file_id = add_file(connection, now, 'donki/poll')
    connection.execute('''INSERT INTO clio.donki_poll
        (endpoint, poll_id, received_at, request_start, request_end, record_count, file_id, sha256)
        VALUES ('CME', %s, %s, %s, %s, 1, %s, %s)''',
        (poll_id, now, now - timedelta(days=30), now, file_id, 'a'*64))
    connection.execute('''INSERT INTO clio.solar_wind_event (endpoint, event_id, observed_at, data)
        VALUES ('CME', 'cme1', %s, %s)''', (now, Jsonb({
            'event_id': 'cme1', 'kind': 'cme', 'status': 'detected', 'source': 'DONKI',
            'available_at': stamp, 'arrival_receipts': [receipt], 'optional': 'future field',
        })))
    arrival = {'simulation_id': 'run1', 'available_at': stamp, 'model_completed_at': stamp,
               'cme_ids': ['cme1'], 'receipts': [receipt]}
    connection.execute('''INSERT INTO clio.enlil_arrival (simulation_id, cme_poll_id, sources, data)
        VALUES ('run1', %s, %s, %s)''', (poll_id, Jsonb({'CME': arrival}), Jsonb(arrival)))
    data = check(EVENTS, 200, headers=headers)
    assert data['polls'][0]['poll_id'] == str(poll_id)
    assert data['latest_attempts']['CME'] == {
        'received_at': '2026-11-24T12:00:00Z', 'last_success_at': '2026-11-24T12:00:00Z', 'error': None,
    }
    assert data['events'][0]['event_id'] == 'cme1' and data['enlil_arrivals'][0]['simulation_id'] == 'run1'
    files = check(FILES, 200, headers=headers, params={'observation': 'donki.CME'})['data']
    assert [row['file']['key'] for row in files] == ['donki/poll']
    connection.execute("UPDATE clio.solar_wind_event SET data = '{}' WHERE event_id = 'cme1'")
    check(EVENTS, 503, headers=headers)

@pytest.mark.parametrize('go_api', [CUSTOM_PUBLIC_BUCKET], indirect=True)
def test_sdo_catalog_uses_the_configured_public_bucket(go_api):
    base_url, dsn, environment = go_api
    migrate_clio(sys.executable, environment)
    now = datetime(2026, 11, 24, 12, tzinfo=UTC)
    with psycopg.connect(dsn, autocommit=True) as connection:
        for index, bucket in enumerate((CUSTOM_PUBLIC_BUCKET, 'argus-public', 'argus-private')):
            add_file_observation(
                connection, 'aia_193_browse', now + timedelta(minutes=index), f'{bucket}/original.jpg',
                bucket=bucket, details={'channel': '193', 'asset_id': f'2026112412_193_{"a" * 64}', 'captured_at': None},
            )
    with httpx.Client(base_url=base_url, trust_env=False) as client:
        response = client.get(SDO, headers={'Authorization': f'Bearer {TOKEN}'})
    assert response.status_code == 200, response.text
    data = response.json()
    load_contracts()[SDO].validate(data)
    assert [image['urls'] for image in data['data']['images']] == [
        {'jpg.original': f'{PUBLIC_BASE}{CUSTOM_PUBLIC_BUCKET}/original.jpg'},
    ]
