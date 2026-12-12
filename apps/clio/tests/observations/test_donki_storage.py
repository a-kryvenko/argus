import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation
from clio.db.models.solar_wind_events import DonkiPoll, EnlilArrival, SolarWindEvent
from clio.ingestion.extras import donki
from clio.ingestion.utils.file_observations import save
from clio_contracts import solar_wind_events as schemas
from sqlalchemy import func, select

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)
METADATA = {'request_start': NOW-timedelta(days=30), 'request_end': NOW+timedelta(days=1)}


async def record(endpoint, rows, *, minute=0):
    return (await donki.record_poll(endpoint, raw=json.dumps(rows).encode(),
        observed_at=NOW+timedelta(minutes=minute), metadata=METADATA))


def counts(storage):
    with storage.engine.connect() as connection:
        return tuple(connection.scalar(select(func.count()).select_from(model))
                     for model in (DonkiPoll, SolarWindEvent, EnlilArrival, FileObservation, File))


def cme(identity='cme1', speed=800):
    return {'activityID': identity, 'startTime': '2026-11-02T00:00Z', 'unused': 'discard-me',
        'cmeAnalyses': [{'speed': speed, 'isMostAccurate': True}]}


def stored_inputs(storage):
    with storage.engine.connect() as connection:
        polls = connection.execute(select(DonkiPoll.__table__)).mappings().all()
        events = connection.scalars(select(SolarWindEvent.data).order_by(SolarWindEvent.endpoint)).all()
        arrivals = connection.scalars(select(EnlilArrival.data)).all()
    return SimpleNamespace(
        polls={row['endpoint']: row for row in polls},
        events=[schemas.SolarWindEvent.model_validate(event) for event in events],
        enlil_arrivals=[schemas.EnlilArrivalInput.model_validate(arrival) for arrival in arrivals],
    )


@pytest.mark.anyio
async def test_repeated_identical_polls_do_not_grow_the_database_or_object_store(storage):
    identities = None
    for minute in range(20):
        (await record('CME', [cme()], minute=minute))
        assert counts(storage) == (1, 1, 0, 0, 1)
        with storage.engine.connect() as connection:
            current = set(connection.execute(select(SolarWindEvent.endpoint, SolarWindEvent.event_id)))
        identities = current if identities is None else identities
        assert current == identities
    assert len(storage.objects) == 1
    inputs = stored_inputs(storage)
    assert [e.event_id for e in inputs.events] == ['cme1']
    assert inputs.polls['CME']['received_at'] == NOW+timedelta(minutes=19)


@pytest.mark.anyio
async def test_original_file_is_registered_by_the_poll_only(storage):
    (await record('CME', [cme(), cme('cme2')]))
    poll = stored_inputs(storage).polls['CME']
    assert counts(storage) == (1, 2, 0, 0, 1)
    assert storage.files()[0]['id'] == poll['file_id']


@pytest.mark.parametrize('raw', [b'broken json', b'{}', b'[NaN]'])
@pytest.mark.anyio
async def test_invalid_download_is_rejected_before_upload(storage, raw):
    with pytest.raises(ValueError):
        (await donki.record_poll('CME', raw=raw, metadata={}))
    assert not storage.objects and counts(storage) == (0, 0, 0, 0, 0)


@pytest.mark.anyio
async def test_only_normalized_data_is_stored_and_reads_need_no_originals(storage, monkeypatch):
    (await record('CME', [cme()]))
    with storage.engine.connect() as connection:
        event = connection.execute(select(SolarWindEvent.data)).scalar_one()
    assert 'discard-me' not in json.dumps(event)
    assert event['initial_speed_km_s'] == 800
    monkeypatch.setattr(donki.datamanager, 'read_file', lambda *a, **k: pytest.fail('Fetched an original'))
    # Other endpoints also update from normalized rows, without re-reading old raw responses.
    (await record('HSS', []))
    inputs = stored_inputs(storage)
    assert inputs.events[0].initial_speed_km_s == 800
    assert {endpoint: row['record_count'] for endpoint, row in inputs.polls.items()} == {'CME': 1, 'HSS': 0}
    assert all('records' not in row for row in inputs.polls.values())


@pytest.mark.anyio
async def test_simulation_ids_are_unique_and_endpoint_deletions_preserve_other_contributions(storage):
    nested = {'link': 'run1', 'modelCompletionTime': '2026-11-03T10:00Z',
        'estimatedShockArrivalTime': '2026-11-04T12:00Z'}
    event = cme(speed=900)
    event['cmeAnalyses'][0]['enlilList'] = [nested]
    cme_poll = (await record('CME', [event]))
    simulation_poll = (await record('WSAEnlilSimulations', [nested]))
    inputs = stored_inputs(storage)
    assert counts(storage) == (2, 1, 1, 0, 2)
    assert inputs.enlil_arrivals[0].cme_ids == ['cme1']
    assert {r.poll_id for r in inputs.enlil_arrivals[0].receipts} == {cme_poll, simulation_poll}
    (await record('WSAEnlilSimulations', [{**nested, 'estimatedShockArrivalTime': None}], minute=1))
    inputs = stored_inputs(storage)
    assert inputs.enlil_arrivals[0].earth_arrival_at is None
    assert inputs.enlil_arrivals[0].cme_ids == ['cme1']
    assert counts(storage) == (2, 1, 1, 0, 2)
    (await record('WSAEnlilSimulations', [], minute=2))
    inputs = stored_inputs(storage)
    assert inputs.enlil_arrivals[0].earth_arrival_at is not None  # still present in CME
    assert len(inputs.enlil_arrivals[0].receipts) == 1
    (await record('WSAEnlilSimulations', [nested], minute=3))
    (await record('CME', [], minute=4))
    inputs = stored_inputs(storage)
    assert inputs.events == [] and inputs.enlil_arrivals[0].cme_ids == []
    assert counts(storage) == (2, 0, 1, 0, 2)
    (await record('WSAEnlilSimulations', [], minute=5))
    assert counts(storage) == (2, 0, 0, 0, 2)


@pytest.mark.anyio
async def test_corrections_update_ids_and_full_responses_remove_missing_events(storage):
    (await record('CME', [cme(), cme('cme2')]))
    (await record('HSS', [{'hssID': 'hss1', 'eventTime': '2026-11-02T00:00Z', 'location': 'L1'}]))
    (await record('CME', [cme(speed=1000)], minute=1))
    inputs = stored_inputs(storage)
    assert {e.event_id: e.initial_speed_km_s for e in inputs.events} == {'cme1': 1000, 'hss1': None}
    assert counts(storage) == (2, 2, 0, 0, 2)
    (await record('CME', [], minute=2))
    inputs = stored_inputs(storage)
    assert [e.event_id for e in inputs.events] == ['hss1']
    assert {endpoint: row['record_count'] for endpoint, row in inputs.polls.items()} == {'CME': 0, 'HSS': 1}
    assert inputs.polls['CME']['received_at'] == NOW+timedelta(minutes=2)
    assert counts(storage) == (2, 1, 0, 0, 2)


@pytest.mark.anyio
async def test_upload_failure_rolls_back_event_changes_deletions_and_success_time(storage, monkeypatch):
    (await record('CME', [cme(), cme('cme2')]))
    def fail(*args, **kwargs):
        raise OSError('S3 unavailable')
    monkeypatch.setattr(donki.datamanager, 'put_immutable_file', fail)
    with pytest.raises(OSError):
        (await record('CME', [cme(speed=1000)], minute=1))
    inputs = stored_inputs(storage)
    assert {e.event_id: e.initial_speed_km_s for e in inputs.events} == {'cme1': 800, 'cme2': 800}
    assert inputs.polls['CME']['received_at'] == NOW
    assert counts(storage) == (1, 2, 0, 0, 1)


@pytest.mark.anyio
async def test_out_of_order_poll_cannot_replace_newer_data(storage):
    latest = (await record('CME', [cme(speed=1000)], minute=2))
    assert (await record('CME', [], minute=1)) == latest
    inputs = stored_inputs(storage)
    assert inputs.events[0].initial_speed_km_s == 1000
    assert inputs.polls['CME']['received_at'] == NOW+timedelta(minutes=2)
    assert counts(storage) == (1, 1, 0, 0, 1) and len(storage.objects) == 1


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
    unrelated = (await save(profile, observation='gong', observed_at=NOW, source_product='gong.live'))
    assert (await donki.restore_legacy_polls()).status == 'complete'
    (await record('HSS', [], minute=2))
    inputs = stored_inputs(storage)
    assert inputs.events[0].initial_speed_km_s == 900
    assert counts(storage) == (2, 1, 0, 1, 3)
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
    assert counts(storage) == (0, 0, 0, 1, 1) and len(storage.objects) == 1
    # A fresh successful response for that endpoint can recover without its old original.
    (await record('CME', [cme(speed=1000)], minute=1))
    assert (await donki.restore_legacy_polls()).status == 'complete'
    assert counts(storage) == (1, 1, 0, 0, 1)
