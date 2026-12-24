import asyncio
import hashlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock, Mock

import pytest
import requests
from clio.db.models.raw_snapshot import RawSnapshot
from clio.ouroboros._storage import cleanup_snapshots, save_snapshot
from clio.ouroboros._utils import get_scouts
from clio.ouroboros.main import _run_scout, penalties
from clio.ouroboros.scouts import Snapshot
from sqlalchemy import select

NOW = datetime(2026, 11, 3, 12, tzinfo=UTC)
SCOUTS = {scout.get_name(): scout for scout in get_scouts()}


def response(content):
    result = MagicMock(status_code=200)
    result.__enter__.return_value = result
    result.iter_content.return_value = [content]
    return result


@pytest.mark.parametrize(
    ("name", "endpoint", "identifier", "stamp"),
    [
        ("cme", "CME", "activityID", "startTime"),
        ("hss", "HSS", "hssID", "eventTime"),
        ("ips", "IPS", "activityID", "eventTime"),
        ("wsa.enlil", "WSAEnlilSimulations", "simulationID", "modelCompletionTime"),
    ],
)
def test_donki_snapshot_contract(project_config, monkeypatch, name, endpoint, identifier, stamp):
    raw = f'[ {{"{identifier}":"run", "{stamp}":"2026-01-01T00:00Z"}} ]'.encode()
    get = Mock(return_value=response(raw))
    monkeypatch.setattr(requests, "get", get)
    source = f"nasa.donki.{name}"
    snapshot = SCOUTS[source].fetch()
    assert get.call_count == 1
    assert get.call_args.args[0] == f"https://ccmc.gsfc.nasa.gov/DONKI-API/get/{endpoint}"
    assert snapshot.source == source
    assert snapshot.content == raw and snapshot.content_type == "application/json"
    params = get.call_args.kwargs["params"]
    assert datetime.fromisoformat(params["endDate"]) - datetime.fromisoformat(params["startDate"]) == timedelta(days=30)


def read_snapshot(storage, source):
    with storage.engine.connect() as connection:
        return (
            connection.execute(select(RawSnapshot.__table__).where(RawSnapshot.source == source))
            .mappings()
            .one()
        )


@pytest.mark.anyio
async def test_current_snapshot_replaces_only_changed_content(storage):
    first = Snapshot("test.snapshot", NOW, b'[ {"a":1} ]', "application/json")
    await save_snapshot(first)
    row = read_snapshot(storage, first.source)
    assert row.changed_at == row.received_at == NOW
    assert row.checksum == hashlib.sha256(first.content).hexdigest()
    assert (
        storage.files()[0]["key"]
        == f"observations/snapshots/test.snapshot/{row.checksum}/original.json"
    )
    assert next(iter(storage.objects.values()))[0] == first.content

    later = replace(first, received_at=NOW + timedelta(minutes=1))
    await save_snapshot(later)
    same = read_snapshot(storage, first.source)
    assert same.received_at == later.received_at and same.changed_at == NOW
    assert same.file_id == row.file_id
    assert storage.client.put_object.call_count == 1

    changed = replace(first, received_at=NOW + timedelta(minutes=2), content=b"[]")
    await save_snapshot(changed)
    await save_snapshot(first)
    latest = read_snapshot(storage, first.source)
    assert latest.received_at == latest.changed_at == changed.received_at
    assert latest.file_id != row.file_id
    assert len(storage.objects) == 1
    assert next(iter(storage.objects.values()))[0] == b"[]"
    assert storage.client.put_object.call_count == 2


@pytest.mark.anyio
async def test_failed_cleanup_retries_without_removing_current_object(storage):
    first = Snapshot("test.snapshot", NOW, b"[1]", "application/json")
    await save_snapshot(first)
    original = storage.client.delete_object.side_effect
    storage.client.delete_object.side_effect = OSError("unavailable")
    await save_snapshot(replace(first, received_at=NOW + timedelta(minutes=1), content=b"[]"))
    assert len(storage.objects) == 2
    storage.client.delete_object.side_effect = original
    await cleanup_snapshots()
    assert len(storage.objects) == 1
    assert next(iter(storage.objects.values()))[0] == b"[]"


@pytest.mark.anyio
async def test_failed_poll_preserves_snapshot_and_triggers_backoff(storage, monkeypatch):
    scout = SCOUTS["nasa.donki.cme"]
    monkeypatch.setattr(requests, "get", Mock(side_effect=[response(b"[]"), response(b"[{}]")]))
    try:
        await _run_scout(scout)
        before = read_snapshot(storage, scout.get_name())
        await _run_scout(scout)
        assert read_snapshot(storage, scout.get_name()) == before
        assert penalties[scout.get_name()][0] == 120
        assert storage.client.put_object.call_count == 1
    finally:
        penalties.pop(scout.get_name(), None)


@pytest.mark.anyio
async def test_simultaneous_sources_keep_both_receipts(storage):
    wsa = Snapshot("nasa.donki.wsa.enlil", NOW, b"[]", "application/json")
    cme = Snapshot("nasa.donki.cme", NOW, b"[]", "application/json")
    await asyncio.gather(save_snapshot(cme), save_snapshot(wsa))
    assert read_snapshot(storage, cme.source).file_id != read_snapshot(storage, wsa.source).file_id
