"""File backfill records links; hourly normalization downloads the originals."""
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
import requests
from clio.backfill import files
from clio.config import ClioObservations, load_observation_config
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.files import gong, sdo
from clio.normalization.normalize import refresh_normalized_observations
from sqlalchemy import insert, select

HOUR = datetime(2026, 11, 2, 10, tzinfo=UTC)
NOW = HOUR + timedelta(hours=1, minutes=50)
METRIC = 'sdo.aia.171.nrt'


def config(observation, days=1):
    policy = load_observation_config().observations[observation].model_copy(update={'backfill_days': days})
    return ClioObservations(observations={observation: policy})


def response(status):
    result = requests.Response()
    result.status_code = status
    return result


def probe(monkeypatch, outcomes):
    """Answer HEAD requests by URL; other files are not published."""
    def head(url, **kwargs):
        outcome = outcomes.get(url, 404)
        if isinstance(outcome, Exception):
            raise outcome
        return response(outcome)
    mock = Mock(side_effect=head)
    monkeypatch.setattr(files.requests, 'head', mock)
    return mock


def links(engine):
    with engine.connect() as connection:
        return connection.execute(select(
            RawObservation.observed_at, RawObservation.source, RawObservation.value,
        ).order_by(RawObservation.observed_at)).all()


@pytest.mark.anyio
async def test_file_published_after_its_hour_is_recovered(storage, scientific_source, monkeypatch):
    url = sdo.observation_url('171', HOUR)
    head = probe(monkeypatch, {url: 200})
    settings = config('aia_171_nrt')

    report = await files.backfill_files(settings, now=NOW)
    assert report.details['files']['aia_171_nrt'] == {'linked': 1, 'unavailable': 23}
    assert report.status == 'partial' and not report.failures
    assert links(storage.engine) == [(HOUR, 'aia.nrt_171', url)]
    assert not storage.objects

    assert (await refresh_normalized_observations(settings, HOUR + timedelta(hours=2))).status == 'complete'
    [file] = storage.files()
    assert storage.objects[file['bucket'], file['key']][0] == scientific_source.content
    with storage.engine.connect() as connection:
        assert connection.execute(select(Observation.observed_at, Observation.metric, Observation.value)).all() == [
            (HOUR, METRIC, str(file['id']))]

    head.reset_mock()
    await files.backfill_files(settings, now=NOW)
    assert url not in [call.args[0] for call in head.call_args_list]
    assert len(links(storage.engine)) == 1


@pytest.mark.anyio
async def test_link_from_a_scout_is_not_requested_again(file_database, monkeypatch):
    hours = [HOUR - timedelta(hours=offset) for offset in range(24)]
    with file_database.begin() as connection:
        connection.execute(insert(RawObservation), [
            {'observed_at': hour, 'received_at': NOW, 'metric': METRIC, 'source': 'sdo.aia.nrt',
             'value': sdo.observation_url('171', hour), 'quality': 'good'} for hour in hours])
    head = probe(monkeypatch, {})
    report = await files.backfill_files(config('aia_171_nrt'), now=NOW)
    assert report.status == 'complete'
    head.assert_not_called()


@pytest.mark.anyio
async def test_stored_hours_need_no_provider_listing(file_database, monkeypatch):
    with file_database.begin() as connection:
        connection.execute(insert(Observation), [
            {'observed_at': HOUR - timedelta(hours=offset), 'metric': 'gong.zqs', 'value': 'retained'}
            for offset in range(24)])
    listing = Mock()
    monkeypatch.setattr(gong, 'candidates', listing)
    report = await files.backfill_files(config('gong'), now=NOW)
    assert report.status == 'complete'
    listing.assert_not_called()


@pytest.mark.anyio
async def test_failed_hour_does_not_hide_other_hours(file_database, monkeypatch):
    url = sdo.observation_url('171', HOUR - timedelta(hours=1))
    probe(monkeypatch, {sdo.observation_url('171', HOUR): 503, url: 200})
    report = await files.backfill_files(config('aia_171_nrt'), now=NOW)
    assert [failure.target for failure in report.failures] == ['aia_171_nrt']
    assert '503' in report.failures[0].message
    assert [link.value for link in links(file_database)] == [url]


@pytest.mark.anyio
async def test_unreachable_host_is_requested_once(file_database, monkeypatch):
    head = probe(monkeypatch, {sdo.observation_url('171', HOUR): requests.ConnectTimeout('offline')})
    report = await files.backfill_files(config('aia_171_nrt'), now=NOW)
    assert [(failure.target, failure.message) for failure in report.failures] == [('aia_171_nrt', 'offline')]
    head.assert_called_once()


@pytest.mark.anyio
async def test_sampling_interval_limits_requested_hours(file_database, monkeypatch):
    settings = config('aia_171_nrt')
    settings.observations['aia_171_nrt'].resolution_minutes = 120
    head = probe(monkeypatch, {})
    await files.backfill_files(settings, now=NOW)
    assert [call.args[0] for call in head.call_args_list] == [
        sdo.observation_url('171', HOUR - timedelta(hours=offset)) for offset in range(0, 24, 2)]


@pytest.mark.anyio
async def test_gong_archive_replaces_an_unusable_live_file(storage, monkeypatch):
    at = HOUR + timedelta(minutes=4)
    name = f'mrzqs{at:%y%m%dt%H%M}c.fits.gz'
    live, archived = gong.LIVE_URL + name, gong.ARCHIVE_URL + name
    stored = HOUR - timedelta(hours=1)
    with storage.engine.begin() as connection:
        connection.execute(insert(Observation).values(observed_at=stored, metric='gong.zqs', value='retained'))
        connection.execute(insert(RawObservation).values(
            observed_at=at, received_at=NOW, metric='gong.zqs', source='swpc.gong.zqs', value=live, quality='good'))
    monkeypatch.setattr(gong, 'candidates', Mock(return_value={
        at: archived, stored: gong.ARCHIVE_URL + 'mrzqs261102t0900c.fits.gz'}))

    def download(url):
        if url == live:
            raise requests.HTTPError('404')
        return b'archived original'

    monkeypatch.setattr(gong, 'download', download)
    monkeypatch.setattr(gong, 'validate_magnetogram', lambda content, observed: observed)
    settings = config('gong')
    report = await files.backfill_files(settings, now=NOW)
    assert report.details['files']['gong']['linked'] == 1
    assert {link.value for link in links(storage.engine)} == {live, archived}

    await refresh_normalized_observations(settings, HOUR + timedelta(hours=2))
    [file] = storage.files()
    assert storage.objects[file['bucket'], file['key']][0] == b'archived original'


@pytest.mark.anyio
async def test_unavailable_gong_archive_is_reported(file_database, monkeypatch):
    monkeypatch.setattr(gong, 'candidates', Mock(side_effect=requests.ConnectTimeout('offline')))
    report = await files.backfill_files(config('gong'), now=NOW)
    assert [(failure.target, failure.message) for failure in report.failures] == [('gong', 'offline')]
    assert report.details['files']['gong'] == {'linked': 0, 'unavailable': 24}
