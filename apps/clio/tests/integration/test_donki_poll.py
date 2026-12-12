"""Normalized DONKI observations in PostgreSQL."""
import json
from datetime import UTC, datetime, timedelta

import pytest


def read_event_inputs(client):
    response = client.get('/internal/v1/observations/solar-wind-events/inputs')
    assert response.status_code == 200, response.text
    return response.json()


def assert_utc_timestamp(value, expected):
    assert value.endswith('Z')
    assert datetime.fromisoformat(value) == expected


@pytest.mark.anyio
async def test_latest_donki_response_replaces_old_events_even_when_empty(file_api):
    from clio.ingestion.extras.donki import record_poll
    now = datetime.now(UTC)
    for minute, content in ((0, b'[{"activityID":"cme1","startTime":"2026-01-01T00:00Z"}]'), (1, b'[]')):
        (await record_poll('CME', raw=content, metadata={'request_start': (now-timedelta(days=30)).isoformat(),
            'request_end': (now+timedelta(days=1)).isoformat()}, observed_at=now+timedelta(minutes=minute)))

    result = read_event_inputs(file_api)
    assert result['polls'][0]['record_count'] == 0 and result['events'] == []
    assert_utc_timestamp(result['latest_attempts']['CME']['received_at'], now+timedelta(minutes=1))


@pytest.mark.anyio
async def test_legacy_metadata_is_pruned_after_normalized_predictions_are_published(file_database, file_api, tmp_path):
    from clio.db.models.file import File
    from clio.db.models.file_observation import FileObservation
    from clio.db.models.solar_wind_events import DonkiPoll, EnlilArrival, SolarWindEvent
    from clio.ingestion.extras.donki import record_poll, restore_legacy_polls
    from clio.ingestion.utils.file_observations import save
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
    (await record_poll('WSAEnlilSimulations', metadata=metadata, observed_at=now,
        raw=json.dumps([{'link': 'run1', 'cmeInputs': [{'CMEID': 'cme1'}],
            'modelCompletionTime': (now-timedelta(hours=1)).isoformat(),
            'estimatedShockArrivalTime': (now+timedelta(days=1)).isoformat()}]).encode()))
    with file_database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(DonkiPoll)) == 2
        assert connection.scalar(select(func.count()).select_from(SolarWindEvent)) == 1
        assert connection.scalar(select(func.count()).select_from(EnlilArrival)) == 1
        assert connection.scalar(select(func.count()).select_from(File)) == 2
        assert connection.scalar(select(func.count()).select_from(FileObservation)) == 0
    result = read_event_inputs(file_api)
    assert result['events'][0]['initial_speed_km_s'] == 900
    assert result['enlil_arrivals'][0]['cme_ids'] == ['cme1']
    assert len(result['polls']) == 2
    assert all(poll['record_count'] == 1 and 'records' not in poll for poll in result['polls'])


@pytest.mark.anyio
async def test_failed_poll_is_distinct_from_last_success(file_database, file_api):
    from clio.db.session import get_db_session
    from clio.ingestion.extras.donki import record_attempt, record_poll

    now = datetime.now(UTC)
    later = now + timedelta(minutes=1)
    (await record_poll('CME', raw=b'[]', observed_at=now,
                metadata={'request_start': now-timedelta(days=30), 'request_end': now+timedelta(days=1)}))
    async with get_db_session() as connection, connection.begin():
        (await record_attempt(connection, 'CME', later, 'Timeout'))
        (await record_attempt(connection, 'HSS', later, 'ConnectionError'))
        (await record_attempt(connection, 'CME', now, 'OutdatedFailure'))
    attempts = read_event_inputs(file_api)['latest_attempts']
    assert_utc_timestamp(attempts['CME']['received_at'], later)
    assert_utc_timestamp(attempts['CME']['last_success_at'], now)
    assert attempts['CME']['error'] == 'Timeout'
    assert_utc_timestamp(attempts['HSS']['received_at'], later)
    assert attempts['HSS']['last_success_at'] is None and attempts['HSS']['error'] == 'ConnectionError'


@pytest.mark.anyio
async def test_repeated_polls_upsert_unique_ids_and_failed_writes_roll_back(file_database, clio_database):
    from clio.db.models.file import File
    from clio.db.models.solar_wind_events import DonkiPoll, SolarWindEvent
    from clio.ingestion.extras import donki as collector
    from sqlalchemy import event, func, select

    now = datetime.now(UTC)
    metadata = {'request_start': now-timedelta(days=30), 'request_end': now+timedelta(days=1)}
    async def record(endpoint, rows, minute):
        return await collector.record_poll(endpoint, raw=json.dumps(rows).encode(), metadata=metadata,
            observed_at=now+timedelta(minutes=minute))

    def successful_poll():
        return select(DonkiPoll.received_at).where(DonkiPoll.endpoint == 'CME')
    cme = {'activityID': 'cme1', 'startTime': (now-timedelta(days=1)).isoformat(), 'cmeAnalyses': [{'speed': 900}]}
    for minute in range(20):
        await record('CME', [cme, {**cme, 'activityID': 'cme2'}], minute)
    await record('HSS', [{'hssID': 'hss1', 'eventTime': (now-timedelta(days=1)).isoformat(), 'location': 'L1'}], 20)
    with file_database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(DonkiPoll)) == 2
        assert connection.scalar(select(func.count()).select_from(SolarWindEvent)) == 3
        assert connection.scalar(select(func.count()).select_from(File)) == 2
        assert connection.scalar(successful_poll()) == now+timedelta(minutes=19)
    def fail_after_deletion(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.startswith('INSERT INTO solar_wind_event'):
            raise RuntimeError('injected write failure')
    async_engine = clio_database[1].sync_engine
    event.listen(async_engine, 'before_cursor_execute', fail_after_deletion)
    try:
        with pytest.raises(RuntimeError, match='injected write failure'):
            await record('CME', [cme], 21)
    finally:
        event.remove(async_engine, 'before_cursor_execute', fail_after_deletion)
    with file_database.connect() as connection:
        assert connection.scalar(select(func.count()).select_from(SolarWindEvent)) == 3
        assert connection.scalar(successful_poll()) == now+timedelta(minutes=19)
    await record('CME', [], 22)
    with file_database.connect() as connection:
        assert connection.scalars(select(SolarWindEvent.event_id)).all() == ['hss1']
        assert connection.scalar(select(func.count()).select_from(DonkiPoll)) == 2
        assert connection.scalar(select(func.count()).select_from(File)) == 2
        assert connection.scalar(successful_poll()) == now+timedelta(minutes=22)
