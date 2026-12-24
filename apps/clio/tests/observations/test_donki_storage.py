import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation
from clio.db.models.raw_snapshot import RawSnapshot
from clio.observationcatalog import DONKI_SOURCES
from clio.ouroboros._storage import save_snapshot
from clio.ouroboros.scouts import Snapshot
from common.data import datamanager
from sqlalchemy import func, select

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)


async def record(endpoint, rows, *, minute=0):
    await save_snapshot(Snapshot(DONKI_SOURCES[endpoint], NOW+timedelta(minutes=minute),
        json.dumps(rows).encode(), 'application/json'))


def counts(storage):
    with storage.engine.connect() as connection:
        return tuple(connection.scalar(select(func.count()).select_from(model))
                     for model in (RawSnapshot, FileObservation, File))


def cme(identity='cme1', speed=800):
    return {'activityID': identity, 'startTime': '2026-11-02T00:00Z', 'unused': 'discard-me',
        'cmeAnalyses': [{'speed': speed, 'isMostAccurate': True}]}


def stored_inputs(storage):
    with storage.engine.connect() as connection:
        polls = connection.execute(select(RawSnapshot.__table__)).mappings().all()
    return {row['source']: row for row in polls}


@pytest.mark.anyio
async def test_repeated_identical_polls_do_not_grow_the_database_or_object_store(storage):
    for minute in range(20):
        (await record('CME', [cme()], minute=minute))
        assert counts(storage) == (1, 0, 1)
    assert len(storage.objects) == 1
    assert storage.client.put_object.call_count == 1
    inputs = stored_inputs(storage)
    assert inputs['nasa.donki.cme']['changed_at'] == NOW
    assert inputs['nasa.donki.cme']['received_at'] == NOW+timedelta(minutes=19)


@pytest.mark.anyio
async def test_original_file_is_registered_by_the_poll_only(storage):
    (await record('CME', [cme(), cme('cme2')]))
    poll = stored_inputs(storage)['nasa.donki.cme']
    assert counts(storage) == (1, 0, 1)
    assert storage.files()[0]['id'] == poll['file_id']


@pytest.mark.anyio
async def test_unchanged_original_is_available_from_its_file_reference(storage):
    await record('CME', [cme()])
    row = stored_inputs(storage)['nasa.donki.cme']
    file = storage.files(id=row['file_id'])[0]
    assert storage.objects[file['bucket'], file['key']][0] == json.dumps([cme()]).encode()
    assert 'records' not in row


@pytest.mark.anyio
async def test_corrections_replace_only_the_updated_snapshot(storage):
    (await record('CME', [cme(), cme('cme2')]))
    (await record('HSS', [{'hssID': 'hss1', 'eventTime': '2026-11-02T00:00Z', 'location': 'L1'}]))
    (await record('CME', [cme(speed=1000)], minute=1))
    inputs = stored_inputs(storage)
    assert inputs['nasa.donki.cme']['checksum'] == hashlib.sha256(json.dumps([cme(speed=1000)]).encode()).hexdigest()
    assert counts(storage) == (2, 0, 2)
    (await record('CME', [], minute=2))
    inputs = stored_inputs(storage)
    assert inputs['nasa.donki.cme']['checksum'] == hashlib.sha256(b'[]').hexdigest()
    assert inputs['nasa.donki.hss']['received_at'] == NOW
    assert inputs['nasa.donki.cme']['received_at'] == NOW+timedelta(minutes=2)
    assert counts(storage) == (2, 0, 2)


@pytest.mark.anyio
async def test_upload_failure_rolls_back_snapshot_and_success_time(storage, monkeypatch):
    (await record('CME', [cme(), cme('cme2')]))
    def fail(*args, **kwargs):
        raise OSError('S3 unavailable')
    monkeypatch.setattr(datamanager,'put_immutable_file', fail)
    with pytest.raises(OSError):
        (await record('CME', [cme(speed=1000)], minute=1))
    inputs = stored_inputs(storage)
    assert len(json.loads(next(iter(storage.objects.values()))[0])) == 2
    assert inputs['nasa.donki.cme']['received_at'] == NOW
    assert counts(storage) == (1, 0, 1)


@pytest.mark.anyio
async def test_out_of_order_poll_cannot_replace_newer_data(storage):
    await record('CME', [cme(speed=1000)], minute=2)
    await record('CME', [], minute=1)
    inputs = stored_inputs(storage)
    assert inputs['nasa.donki.cme']['checksum'] == hashlib.sha256(json.dumps([cme(speed=1000)]).encode()).hexdigest()
    assert inputs['nasa.donki.cme']['received_at'] == NOW+timedelta(minutes=2)
    assert counts(storage) == (1, 0, 1) and len(storage.objects) == 1


@pytest.mark.anyio
async def test_same_response_refreshes_only_received_at(storage):
    await record("CME", [cme()])
    before = stored_inputs(storage)

    later = NOW + timedelta(minutes=5)
    await record("CME", [cme()], minute=5)
    after = stored_inputs(storage)
    poll = after["nasa.donki.cme"]
    assert poll["changed_at"] == NOW
    assert poll["received_at"] == later
    assert poll["file_id"] == before["nasa.donki.cme"]["file_id"]
    assert storage.client.put_object.call_count == 1
