import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from prophet.services.proswin import worker

CLIO, WEB = object(), object()


def observation_inputs(as_of):
    return SimpleNamespace(as_of=as_of, read_at=pd.Timestamp.now(tz='UTC'))


def test_worker_retries_transient_network_failure(monkeypatch):
    calls = []
    def request(url, **kwargs):
        calls.append(url)
        if len(calls) < 3:
            raise httpx.ConnectError('offline')
        return httpx.Response(200, request=httpx.Request('GET', url))
    monkeypatch.setattr(worker.time, 'sleep', lambda _: None)
    assert worker.get(SimpleNamespace(get=request), 'https://example.test').status_code == 200
    assert len(calls) == 3


def test_failed_slot_resumes_and_completed_slot_is_immutable(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz='UTC')
    slot = now.floor('h') - pd.Timedelta(hours=1)
    content = b'fits'
    sha = hashlib.sha256(content).hexdigest()
    state = {'fail': True, 'loaded': 0, 'predictions': 0, 'downloads': 0}
    native = tmp_path / 'native.fits'
    native.write_bytes(content)
    monkeypatch.setattr(worker, 'cache_root', lambda: tmp_path)

    def physical_features(*_):
        assert state['loaded'], 'Trusted vendor modules must be registered before physical features'
        return [400.] * 63
    monkeypatch.setattr(worker, 'physical_features', physical_features)

    def get(client, url, **kwargs):
        if url == worker.SUNSPOTS_URL:
            assert client is WEB, 'The Clio token must not be sent to other hosts'
            return SimpleNamespace(content=b'2026;1;2026.0;100;0;1;1\n')
        assert client is CLIO and url == '/internal/v1/files'
        return SimpleNamespace(json=lambda: {'data': [{
            'file': {'bucket': 'argus-private', 'timestamp': now.isoformat()},
            'observed_at': slot.isoformat(), 'sha256': sha}]})
    monkeypatch.setattr(worker, 'get', get)

    def download(*_):
        state['downloads'] += 1
        if state['fail']:
            raise OSError('offline')
        return nullcontext(native)
    monkeypatch.setattr(worker, 'temporary_file', download)

    def predict(*_):
        state['predictions'] += 1
        return [500., 520., 480., 510., 540.]

    def load_runtime():
        state['loaded'] += 1
        return SimpleNamespace(crop=lambda *_: None, predict=predict)

    def run(as_of=None, load_runtime=load_runtime):
        worker.cycle(observation_inputs(as_of or pd.Timestamp.now(tz='UTC')),
                     clio=CLIO, web=WEB, load_runtime=load_runtime)

    run()
    assert not list((tmp_path / 'predictions').glob('*.json'))
    assert state['downloads'] == 1

    state['fail'] = False
    run()
    path, = (tmp_path / 'predictions').glob('*.json')
    saved = path.read_bytes()
    record = json.loads(saved)
    assert pd.Timestamp(record['available_at']) >= now
    assert pd.Timestamp(record['valid_time']) == slot + pd.Timedelta(hours=96)

    def unexpected_model_load():
        raise AssertionError('Cached predictions must not load the neural model')
    assert record['value'] == 500 and record['ensemble_value'] == 510
    run(as_of=pd.Timestamp(record['source_cutoff']), load_runtime=unexpected_model_load)
    run(load_runtime=unexpected_model_load)
    assert path.read_bytes() == saved and state['predictions'] == 1

    # Records written before the ensemble existed are computed again.
    path.write_text(json.dumps({key: value for key, value in record.items() if key != 'ensemble_value'}))
    run()
    assert json.loads(path.read_text())['ensemble_value'] == 510

    path.write_text('{broken')
    run()
    assert json.loads(path.read_text())['value'] == 500
    assert state['predictions'] == 3


def test_worker_downloads_fits_from_object_storage_without_clio_file_requests(tmp_path, monkeypatch):
    from uuid import uuid4

    from common.data import datamanager as object_files
    now = pd.Timestamp.now(tz='UTC')
    hour = now.floor('h')
    slot = hour - pd.Timedelta(hours=1)
    content = b'fits from S3'
    sha = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(worker, 'cache_root', lambda: tmp_path)
    monkeypatch.setattr(worker, 'physical_features', lambda *_: [400.] * 63)
    (tmp_path / 'sunspots.csv').write_bytes(b'2026;1;2026.0;100;0;1;1\n')
    (tmp_path / 'sunspots.json').write_text(json.dumps({'retrieved_at': slot.isoformat(),
        'sha256': hashlib.sha256((tmp_path / 'sunspots.csv').read_bytes()).hexdigest()}))
    reference = {'id': str(uuid4()), 'timestamp': now.isoformat(), 'bucket': 'argus-private', 'key': 'images/SDO/aia171/slot/original.fits'}

    def get(client, url, **kwargs):
        assert client is CLIO and url == '/internal/v1/files', 'Clio must only serve a JSON catalog'
        assert kwargs['params']['start'] == f'{hour-pd.Timedelta(hours=95):%Y-%m-%dT%H:%M:%SZ}'
        assert kwargs['params']['end'] == f'{hour+pd.Timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}'
        channel = kwargs['params']['observation']
        observed = slot + pd.Timedelta(minutes=-4 if channel == 'aia_171_nrt' else 6)
        return SimpleNamespace(json=lambda: {'data': [{'file': reference,
            'observed_at': observed.isoformat(),
            'sha256': sha}]})
    monkeypatch.setattr(worker, 'get', get)
    monkeypatch.setattr(object_files, 'read_file', lambda bucket, key, **kwargs: content)

    def crop(path, *_):
        assert path.read_bytes() == content
    runtime = SimpleNamespace(crop=crop, predict=lambda *_: [500.] * 5)
    worker.cycle(observation_inputs(now), clio=CLIO, web=WEB, load_runtime=lambda: runtime)
    path, = (tmp_path / 'predictions').glob('*.json')
    record = json.loads(path.read_text())
    assert pd.Timestamp(record['image_slot']) == slot
    assert set(record['image_receipts']) == {'171', '211'}


@pytest.mark.parametrize('offset', [-11, 11])
def test_images_far_from_the_hour_are_not_used(monkeypatch, offset):
    now = pd.Timestamp('2026-11-24T12:30Z')
    observed = pd.Timestamp('2026-11-24T11:00Z') + pd.Timedelta(minutes=offset)
    monkeypatch.setattr(worker, 'get', lambda *_, **__: SimpleNamespace(json=lambda: {'data': [
        {'file': {'timestamp': now.isoformat()}, 'observed_at': observed.isoformat(), 'sha256': ''}]}))
    assert worker.select_images(CLIO, now) == {}
