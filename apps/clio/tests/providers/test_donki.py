import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import requests
from clio.ouroboros.scouts import _donki as donki


@pytest.mark.parametrize('content', [b'null', b'{}', b'[1]', b'<html>error</html>', b'[{"speed":NaN}]'])
def test_invalid_responses_are_not_empty_successes(content):
    with pytest.raises(ValueError):
        donki.decode(content)


def test_empty_feed_and_response_size_limit():
    assert donki.decode(b'[]') == []
    with pytest.raises(ValueError, match='8 MiB'):
        donki.decode(b' '*(donki.MAX_BYTES+1))


def response(content):
    result = MagicMock(status_code=200)
    result.__enter__.return_value = result
    result.iter_content.return_value = [content]
    return result


def test_oversized_download_stops_before_reading_the_next_chunk(monkeypatch):
    def chunks():
        yield b' ' * donki.MAX_BYTES
        yield b' '
        pytest.fail('Read past the response limit')

    oversized = response(b'')
    oversized.iter_content.return_value = chunks()
    monkeypatch.setattr(requests, 'get', Mock(return_value=oversized))
    with pytest.raises(ValueError, match='8 MiB'):
        donki.fetch_snapshot('CME', 30, datetime.now(UTC))


def test_public_api_request_is_bounded_and_uses_current_endpoint(monkeypatch):
    raw = b'[{"activityID":"cme1","startTime":"2026-10-13T00:00Z"}]'
    get = Mock(return_value=response(raw))
    monkeypatch.setattr(requests, 'get', get)
    now = datetime(2026, 10, 13, tzinfo=UTC)
    snapshot = donki.fetch_snapshot('CME', 30, now)
    assert snapshot.content == raw
    assert get.call_args.kwargs['timeout'] == (10, 45)
    assert get.call_args.args[0] == 'https://ccmc.gsfc.nasa.gov/DONKI-API/get/CME'
    assert get.call_args.kwargs['allow_redirects'] is False
    assert get.call_args.kwargs['params'] == {'startDate': '2026-09-13', 'endDate': '2026-10-13'}


@pytest.mark.parametrize('row', [{}, {'activityID': 'cme1'},
    {'activityID': 'cme1', 'startTime': '2026-10-13T00:00:00'},
    {'activityID': 'cme1', 'startTime': 'invalid'}])
def test_unrecognized_records_cannot_silently_become_a_quiet_feed(row, monkeypatch):
    monkeypatch.setattr(requests, 'get', Mock(return_value=response(json.dumps([row]).encode())))
    with pytest.raises(ValueError):
        donki.fetch_snapshot('CME', 30, datetime.now(UTC))


def test_collection_retains_exact_bytes_and_empty_success_but_skips_failures(storage, monkeypatch):
    import asyncio

    from clio.ingestion.extras import donki as collector
    policy = SimpleNamespace(lookback_days=30)
    raw = b'[ {"activityID": "cme1", "startTime": "2026-10-13T00:00Z"} ]'

    def get(url, **kwargs):
        if url.endswith('/IPS'):
            raise requests.Timeout('private network details')
        return response(raw if url.endswith('/CME') else b'[]')

    monkeypatch.setattr(requests, 'get', get)
    before = datetime.now(UTC)
    report = asyncio.run(collector.collect(policy))
    assert report.status == 'partial'
    assert [failure.target for failure in report.failures] == ['IPS']
    from clio.db.models.raw_snapshot import RawSnapshot
    from sqlalchemy import select
    with storage.engine.connect() as connection:
        saved = [SimpleNamespace(**row) for row in connection.execute(
            select(RawSnapshot.__table__).order_by(RawSnapshot.received_at)).mappings()]
    assert len(saved) == 3
    cme = saved[0]
    assert storage.objects['argus-private', storage.files(id=cme.file_id)[0]['key']][0] == raw
    assert cme.checksum == hashlib.sha256(raw).hexdigest() and cme.received_at >= before
    assert storage.objects['argus-private', storage.files(id=saved[1].file_id)[0]['key']][0] == b'[]'
    assert {row.source for row in saved} == {'nasa.donki.cme', 'nasa.donki.wsa.enlil', 'nasa.donki.hss'}
    assert len(storage.objects) == 3


def test_collection_reports_busy_without_requesting_endpoints(monkeypatch):
    import asyncio
    from contextlib import nullcontext

    from clio.ingestion.extras import donki as collector

    monkeypatch.setattr(collector, 'ingestion_lock', Mock(return_value=nullcontext(False)))
    fetch = Mock()
    monkeypatch.setattr(requests, 'get', fetch)

    report = asyncio.run(collector.collect(SimpleNamespace(lookback_days=30)))
    assert report.status == 'busy'
    assert report.failures == []
    fetch.assert_not_called()

