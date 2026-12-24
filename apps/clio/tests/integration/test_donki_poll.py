"""DONKI snapshot references in PostgreSQL."""
import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest
from clio.observationcatalog import DONKI_SOURCES
from clio.ouroboros._storage import save_snapshot
from clio.ouroboros.scouts import Snapshot


def read_event_inputs(client):
    response = client.get('/internal/v1/observations/solar-wind-events/inputs')
    assert response.status_code == 200, response.text
    return response.json()


def assert_utc_timestamp(value, expected):
    assert value.endswith('Z')
    assert datetime.fromisoformat(value) == expected


@pytest.mark.anyio
async def test_latest_donki_response_replaces_old_snapshot_even_when_empty(file_api):
    now = datetime.now(UTC)
    for minute, content in ((0, b'[{"activityID":"cme1","startTime":"2026-01-01T00:00Z"}]'), (1, b'[]')):
        await save_snapshot(Snapshot('nasa.donki.cme', now+timedelta(minutes=minute), content, 'application/json'))

    result = read_event_inputs(file_api)
    assert result['polls'][0]['sha256'] == hashlib.sha256(b'[]').hexdigest()
    assert_utc_timestamp(result['polls'][0]['received_at'], now+timedelta(minutes=1))


@pytest.mark.anyio
async def test_legacy_metadata_is_pruned_after_snapshots_are_registered(file_database, file_api, tmp_path):
    from clio.db.models.file import File
    from clio.db.models.file_observation import FileObservation
    from clio.db.models.raw_snapshot import RawSnapshot
    from clio.files.storage import save
    from clio.ouroboros._legacy_donki import restore_legacy_polls
    from sqlalchemy import func, select

    now = datetime.now(UTC)
    metadata = {'request_start': now-timedelta(days=30), 'request_end': now+timedelta(days=1)}
    cme = {'activityID': 'cme1', 'startTime': (now-timedelta(days=1)).isoformat(),
        'cmeAnalyses': [{'speed': 900}]}
    path = tmp_path / 'original.json'
    path.write_text(json.dumps([cme]))
    (await save(path, observation='donki.CME', observed_at=now, source_product='CME',
        details=dict(metadata, records=[cme])))
    assert (await restore_legacy_polls()).status == 'complete'
    raw = json.dumps([{'link': 'run1', 'cmeInputs': [{'CMEID': 'cme1'}],
        'modelCompletionTime': (now-timedelta(hours=1)).isoformat(),
        'estimatedShockArrivalTime': (now+timedelta(days=1)).isoformat()}]).encode()
    await save_snapshot(Snapshot('nasa.donki.wsa.enlil', now, raw, 'application/json'))
    with file_database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(RawSnapshot)) == 2
        assert connection.scalar(select(func.count()).select_from(File)) == 2
        assert connection.scalar(select(func.count()).select_from(FileObservation)) == 0
    result = read_event_inputs(file_api)
    assert [poll['endpoint'] for poll in result['polls']] == ['CME', 'WSAEnlilSimulations']
    assert all(poll['file']['key'].endswith('original.json') for poll in result['polls'])
    assert len(result['polls']) == 2
    assert all(not {'record_count', 'request_start', 'request_end', 'records'}.intersection(poll) for poll in result['polls'])


@pytest.mark.anyio
async def test_repeated_polls_upsert_unique_ids_and_failed_writes_roll_back(file_database, clio_database):
    from clio.db.models.file import File
    from clio.db.models.raw_snapshot import RawSnapshot
    from sqlalchemy import event, func, select

    now = datetime.now(UTC)

    async def record(endpoint, rows, minute):
        await save_snapshot(Snapshot(DONKI_SOURCES[endpoint], now+timedelta(minutes=minute),
            json.dumps(rows).encode(), 'application/json'))

    def successful_poll():
        return select(RawSnapshot.received_at).where(RawSnapshot.source == 'nasa.donki.cme')
    cme = {'activityID': 'cme1', 'startTime': (now-timedelta(days=1)).isoformat(), 'cmeAnalyses': [{'speed': 900}]}
    for minute in range(20):
        await record('CME', [cme, {**cme, 'activityID': 'cme2'}], minute)
    await record('HSS', [{'hssID': 'hss1', 'eventTime': (now-timedelta(days=1)).isoformat(), 'location': 'L1'}], 20)
    with file_database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(RawSnapshot)) == 2
        assert connection.scalar(select(func.count()).select_from(File)) == 2
        assert connection.scalar(successful_poll()) == now+timedelta(minutes=19)
    def fail_before_update(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.startswith('UPDATE raw_snapshots'):
            raise RuntimeError('injected write failure')
    async_engine = clio_database[1].sync_engine
    event.listen(async_engine, 'before_cursor_execute', fail_before_update)
    try:
        with pytest.raises(RuntimeError, match='injected write failure'):
            await record('CME', [cme], 21)
    finally:
        event.remove(async_engine, 'before_cursor_execute', fail_before_update)
    with file_database.connect() as connection:
        assert connection.scalar(successful_poll()) == now+timedelta(minutes=19)
    await record('CME', [], 22)
    with file_database.connect() as connection:
        assert connection.scalar(select(RawSnapshot.checksum).where(
            RawSnapshot.source == 'nasa.donki.cme')) == hashlib.sha256(b'[]').hexdigest()
        assert connection.scalar(select(func.count()).select_from(RawSnapshot)) == 2
        assert connection.scalar(select(func.count()).select_from(File)) == 2
        assert connection.scalar(successful_poll()) == now+timedelta(minutes=22)
