"""Verify the forecast writer against a disposable PostgreSQL and SeaweedFS."""
import csv
import gzip
import hashlib
from datetime import UTC, datetime, timedelta
from io import StringIO
from unittest.mock import AsyncMock

import pytest
from botocore.exceptions import ClientError
from clio_contracts.observation import Observation
from common import config as common_config
from common.data import datamanager
from common.schemas.solar_wind_events import SolarWindEventForecast
from forecast.inputs import ForecastInputs
from prophet.services import summary, verification
from prophet.services.generation import cycle
from prophet.services.generation.service import GenerationFailed
from prophet.services.inputs import loader
from prophet.services.releases.publication import read_release
from prophet.services.releases.recording import RunRecorder

from tests.support.database import runtime

from .storage import (
    forecast_s3,
    product_artifacts,
    recorder_database,
    recorder_setup,
    store_product,
)

__all__ = ['forecast_s3', 'recorder_database', 'recorder_setup']

pytestmark = pytest.mark.anyio


async def test_s3_write_can_be_retried_and_published(recorder_setup, forecast_s3, monkeypatch):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    key = f'prophet/forecasts/dst/{run.run_id}/dst_quantile.csv.gz'
    create = datamanager.create_immutable_file

    def create_before_transaction(*args, **kwargs):
        assert not writer.session.in_transaction()
        return create(*args, **kwargs)

    monkeypatch.setattr(datamanager, 'create_immutable_file', create_before_transaction)
    try:
        with monkeypatch.context() as storage:
            storage.setattr(datamanager, 's3_client', forecast_s3)
            artifact, = product_artifacts()
            content = artifact.content
            metadata = {'bounds': (1, 2), 'enabled': True}
            await run.store(artifact.name, content, metadata, artifact.row_count, artifact.columns)
            await run.store(artifact.name, content, metadata, artifact.row_count, artifact.columns)
            with pytest.raises(ValueError, match='Conflicting forecast artifact row'):
                await run.store(artifact.name, content, {**metadata, 'enabled': 1}, artifact.row_count, artifact.columns)
        published = await run.finish()
        with runtime(dsn, 'prophet', passwords) as conn:
            rows = conn.execute("""SELECT object_key,sha256,issue_time FROM prophet.forecast_artifact
                WHERE run_id=%s""", (run.run_id,)).fetchall()
        assert rows == [(key, hashlib.sha256(content).hexdigest(), datetime(2026, 9, 13, tzinfo=UTC))]
        release = await read_release('dst', published.release_id)
        assert release.artifacts[0].csv_text.encode() == content
        assert release.artifacts[0].model_info == {'bounds': [1, 2], 'enabled': True}
        assert datamanager.read_file('argus-private', key) == gzip.compress(content, mtime=0)
    finally:
        forecast_s3.delete_object(Bucket='argus-private', Key=key)


@pytest.mark.parametrize('same_size', [False, True])
async def test_existing_object_must_match_upload(recorder_setup, forecast_s3, monkeypatch, same_size):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    key = f'prophet/forecasts/dst/{run.run_id}/dst_quantile.csv.gz'
    artifact, = product_artifacts()
    compressed = gzip.compress(artifact.content, mtime=0)
    body = b'x' * (len(compressed) if same_size else 1)
    forecast_s3.put_object(Bucket='argus-private', Key=key, Body=body)
    try:
        with monkeypatch.context() as storage:
            storage.setattr(datamanager, 's3_client', forecast_s3)
            expected = 'different content' if same_size else 'different size'
            with pytest.raises(ValueError, match=expected):
                await store_product(run)
        with runtime(dsn, 'prophet', passwords) as conn:
            assert conn.execute('SELECT 1 FROM prophet.forecast_artifact WHERE run_id=%s', (run.run_id,)).fetchone() is None
        assert datamanager.read_file('argus-private', key) == body
    finally:
        forecast_s3.delete_object(Bucket='argus-private', Key=key)


async def test_s3_upload_failure_records_a_failed_run_without_an_artifact(recorder_setup, forecast_s3, monkeypatch):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    config.models_registry = {'models': {}}
    monkeypatch.setattr(common_config, 'get_config', lambda: config)
    now = datetime.now(UTC)
    inputs = ForecastInputs(as_of=now, read_at=now, observations=Observation(points=[]))
    monkeypatch.setattr(loader, 'load_product_inputs', AsyncMock(return_value=inputs))
    monkeypatch.setattr(cycle, 'calculate_product', lambda _: list(product_artifacts()))
    monkeypatch.setattr(cycle, 'execute', lambda calculate, request, **_: calculate(request))

    # The read-only identity receives a real SeaweedFS rejection on PutObject.
    with monkeypatch.context() as reader:
        reader.setattr(datamanager, 's3_client', None)
        try:
            with pytest.raises(GenerationFailed) as caught:
                await cycle.generate('dst', writer=writer)
        finally:
            if datamanager.s3_client is not None:
                datamanager.s3_client.close()
    error = caught.value.failures['dst']
    assert isinstance(error, ClientError)
    assert error.response['ResponseMetadata']['HTTPStatusCode'] == 403
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT status FROM prophet.forecast_run').fetchall() == [('failed',)]
        assert conn.execute('SELECT count(*) FROM prophet.forecast_artifact').fetchone() == (0,)
        assert conn.execute('SELECT count(*) FROM prophet.forecast_release').fetchone() == (0,)


async def test_verification_continues_after_missing_forecast_object(recorder_setup, forecast_s3, monkeypatch, caplog):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    old = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(old, issue=(now - timedelta(days=7, hours=5)).isoformat())
    unavailable = await old.finish()
    forecast_s3.delete_object(Bucket='argus-private', Key=f'prophet/forecasts/dst/{old.run_id}/dst_quantile.csv.gz')
    issue = now - timedelta(days=7, hours=3)
    new = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(new, issue=issue.isoformat())
    readable = await new.finish()
    truth = {'source': verification.OBSERVATION_SOURCE, 'status': 'provisional', 'points': [
        {'valid_time': (issue + timedelta(hours=1)).isoformat(), 'metric': 'dst', 'value': -5.0, 'sample_count': None},
    ]}
    monkeypatch.setattr(verification, 'read_targets', lambda start, end: truth)

    summary = await verification.verify('dst', writer=writer, now=now)
    assert summary['skipped_releases'] == 1
    assert summary['products']['dst']['dst_quantile']['verified'] == 1
    assert str(unavailable.release_id) in caplog.text
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT release_id FROM prophet.forecast_verification').fetchall() == [(readable.release_id,)]


async def test_large_event_report_can_be_published_and_read(recorder_setup, forecast_s3, monkeypatch):
    _, _, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    issue = datetime(2026, 9, 13, tzinfo=UTC)
    clock = issue.isoformat()
    report = SolarWindEventForecast(
        issue_time=issue, source_status={}, l1_detections=[],
        events=[{'event_id': str(index), 'kind': 'cme', 'status': 'detected',
                 'source': 'DONKI', 'available_at': clock} for index in range(1200)],
    )
    report_json = report.model_dump_json()
    assert len(report_json) > 128 * 1024
    columns = ['issue_time', 'valid_time', 'lead_hours', 'event_count', 'detection_count', 'report_json']
    stream = StringIO()
    csv_writer = csv.writer(stream)
    csv_writer.writerow(columns)
    csv_writer.writerow((clock, clock, 0, len(report.events), 0, report_json))
    content = stream.getvalue().encode()
    compressed = gzip.compress(content, mtime=0)
    product = 'solar-wind-events'
    name = 'solar_wind_events'
    run = await RunRecorder.begin(product, 'manual', config, writer=writer)
    key = f'prophet/forecasts/{product}/{run.run_id}/{name}.csv.gz'
    try:
        await run.store(name, content, {}, 1, columns)
        await run.finish()
        assert datamanager.read_file('argus-private', key) == compressed
        assert await summary.read_event_forecast() == report
    finally:
        forecast_s3.delete_object(Bucket='argus-private', Key=key)
