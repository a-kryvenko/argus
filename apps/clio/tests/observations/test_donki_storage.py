import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation
from clio.db.models.raw_snapshot import RawSnapshot
from clio.ingestion.extras import donki
from clio.ingestion.utils.file_observations import save
from sqlalchemy import func, select

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)
METADATA = {'request_start': NOW-timedelta(days=30), 'request_end': NOW+timedelta(days=1)}


async def record(endpoint, rows, *, minute=0):
    return (await donki.record_poll(endpoint, raw=json.dumps(rows).encode(),
        observed_at=NOW+timedelta(minutes=minute)))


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


@pytest.mark.parametrize('raw', [b'broken json', b'{}', b'[NaN]'])
@pytest.mark.anyio
async def test_invalid_download_is_rejected_before_upload(storage, raw):
    with pytest.raises(ValueError):
        (await donki.record_poll('CME', raw=raw))
    assert not storage.objects and counts(storage) == (0, 0, 0)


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
    monkeypatch.setattr(donki.datamanager, 'put_immutable_file', fail)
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
async def test_legacy_snapshots_are_imported_once_and_removed_without_touching_other_files(storage, tmp_path):
    original = tmp_path / 'original.json'
    for minute, speed in ((0, 700), (1, 900)):
        original.write_text(json.dumps([cme(speed=speed)]))
        (await save(original, observation='donki.CME', observed_at=NOW+timedelta(minutes=minute),
            source_product='CME', details=dict(METADATA, records=[cme(speed=speed)])))
    profile = tmp_path / 'original.nc'
    profile.write_bytes(b'legacy profile')
    (await save(profile, observation='enlil', observed_at=NOW, source_product='noaa.enlil',
        details={'payload': {'points': [{'speed_km_s': 900}]}}))
    unrelated = (await save(profile, observation='gong', observed_at=NOW, source_product='gong.archive'))
    assert (await donki.restore_legacy_polls()).status == 'complete'
    (await record('HSS', [], minute=2))
    inputs = stored_inputs(storage)
    assert inputs['nasa.donki.cme']['received_at'] == NOW+timedelta(minutes=1)
    assert counts(storage) == (2, 1, 3)
    with storage.engine.connect() as connection:
        assert connection.execute(select(FileObservation.id)).scalar_one() == unrelated['id']
    assert len(storage.objects) == 5  # originals are preserved; no DB snapshot history remains


@pytest.mark.anyio
async def test_corrupt_legacy_original_rolls_back_import_and_keeps_existing_receipts(storage, tmp_path):
    original = tmp_path / 'original.json'
    original.write_text(json.dumps([cme()]))
    receipt = (await save(original, observation='donki.CME', observed_at=NOW, source_product='CME',
        details=dict(METADATA, records=[cme()])))
    location = 'argus-private', receipt['file']['key']
    storage.objects[location] = (b'[]', *storage.objects[location][1:])
    with pytest.raises(ValueError, match='checksum'):
        (await donki.restore_legacy_polls())
    assert counts(storage) == (0, 1, 1) and len(storage.objects) == 1
    # A fresh successful response for that endpoint can recover without its old original.
    (await record('CME', [cme(speed=1000)], minute=1))
    assert (await donki.restore_legacy_polls()).status == 'complete'
    assert counts(storage) == (1, 0, 1)


@pytest.mark.anyio
async def test_same_response_refreshes_only_received_at(storage):
    raw = b'[{"activityID":"cme1","startTime":"2026-11-03T12:01Z"}]'
    await donki.record_poll("CME", raw=raw, observed_at=NOW)
    before = stored_inputs(storage)

    later = NOW + timedelta(minutes=5)
    await donki.record_poll("CME", raw=raw, observed_at=later)
    after = stored_inputs(storage)
    poll = after["nasa.donki.cme"]
    assert poll["changed_at"] == NOW
    assert poll["received_at"] == later
    assert poll["file_id"] == before["nasa.donki.cme"]["file_id"]
    assert storage.client.put_object.call_count == 1
