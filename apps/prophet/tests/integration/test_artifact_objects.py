"""Verify the forecast writer against a disposable PostgreSQL and SeaweedFS."""
import csv
import gzip
import hashlib
import json
from argparse import Namespace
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
from prophet.commands import artifact_storage, backfill_artifact_issue_time
from prophet.services import summary, verification
from prophet.services.generation import cycle
from prophet.services.generation.service import GenerationFailed
from prophet.services.inputs import loader
from prophet.services.releases.publication import read_release
from prophet.services.releases.recording import RunRecorder
from psycopg.types.json import Jsonb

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
    monkeypatch.setenv('PROPHET_ARTIFACT_STORAGE', 's3')
    config.project_config = {'prophet': {'artifact_storage': 'database'}}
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
            rows = conn.execute("""SELECT csv_gzip,object_key,sha256,issue_time FROM prophet.forecast_artifact
                WHERE run_id=%s""", (run.run_id,)).fetchall()
        assert rows == [(None, key, hashlib.sha256(content).hexdigest(), datetime(2026, 9, 13, tzinfo=UTC))]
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
    monkeypatch.delenv('PROPHET_ARTIFACT_STORAGE', raising=False)
    config.project_config = {'prophet': {'artifact_storage': 's3'}}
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
    monkeypatch.setenv('PROPHET_ARTIFACT_STORAGE', 's3')
    config.models_registry = {'models': {}}
    monkeypatch.setattr(common_config, 'get_config', lambda: config)
    now = datetime.now(UTC)
    inputs = ForecastInputs(as_of=now, read_at=now, observations=Observation(points=[]))
    monkeypatch.setattr(loader, 'load_product_inputs', AsyncMock(return_value=inputs))
    monkeypatch.setattr(cycle, 'calculate_product', lambda _: list(product_artifacts()))
    monkeypatch.setattr(cycle, 'execute', lambda calculate, request, **_: calculate(request))

    # The read-only identity receives a real SeaweedFS rejection on PutObject.
    with pytest.raises(GenerationFailed) as caught:
        await cycle.generate('dst', writer=writer)
    error = caught.value.failures['dst']
    assert isinstance(error, ClientError)
    assert error.response['ResponseMetadata']['HTTPStatusCode'] == 403
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT status FROM prophet.forecast_run').fetchall() == [('failed',)]
        assert conn.execute('SELECT count(*) FROM prophet.forecast_artifact').fetchone() == (0,)
        assert conn.execute('SELECT count(*) FROM prophet.forecast_release').fetchone() == (0,)


async def test_storage_migration_can_resume_after_failed_and_active_runs(recorder_setup, forecast_s3, monkeypatch, capsys):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    finished = []
    for _ in range(2):
        run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
        content = (await store_product(run)).encode()
        await run.finish()
        finished.append(run.run_id)
    bad, good = sorted(finished)
    running = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(running)
    damaged = gzip.compress(content + b'corrupt', mtime=0)
    with runtime(dsn, 'prophet', passwords) as conn:
        original = conn.execute('SELECT csv_gzip FROM prophet.forecast_artifact WHERE run_id=%s', (bad,)).fetchone()[0]
        conn.execute('UPDATE prophet.forecast_artifact SET csv_gzip=%s WHERE run_id=%s', (damaged, bad))
        conn.execute('UPDATE prophet.forecast_artifact SET issue_time=NULL WHERE run_id=%s', (good,))
        before_bytes = conn.execute('SELECT sum(octet_length(csv_gzip)) FROM prophet.forecast_artifact').fetchone()[0]

    args = Namespace(batch=1, dry_run=True)
    assert (await artifact_storage.run(args)) == 0
    assert json.loads(capsys.readouterr().out) == {'dry_run': True, 'remaining': 3, 'remaining_bytes': before_bytes}
    args.dry_run = False
    assert (await artifact_storage.run(args)) == 1
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT count(*) FROM prophet.forecast_artifact WHERE object_key IS NOT NULL').fetchone() == (0,)

    monkeypatch.setenv('PROPHET_ARTIFACT_STORAGE', 's3')
    try:
        with monkeypatch.context() as storage:
            storage.setattr(datamanager, 's3_client', forecast_s3)
            assert (await artifact_storage.run(args)) == 1
            summary = json.loads(capsys.readouterr().out)
            assert (summary['migrated'], summary['failed'], summary['remaining']) == (1, 1, 2)
            with pytest.raises(FileNotFoundError):
                datamanager.read_file('argus-private', f'prophet/forecasts/dst/{bad}/dst_quantile.csv.gz')
            with runtime(dsn, 'prophet', passwords) as conn:
                assert conn.execute("""SELECT run_id,issue_time FROM prophet.forecast_artifact
                    WHERE csv_gzip IS NULL""").fetchall() == [(good, datetime(2026, 9, 13, tzinfo=UTC))]
                assert conn.execute("""SELECT csv_gzip FROM prophet.forecast_artifact
                    WHERE run_id=%s AND object_key IS NULL""", (bad,)).fetchone() == (damaged,)
                conn.execute('UPDATE prophet.forecast_artifact SET csv_gzip=%s WHERE run_id=%s', (original, bad))

            read_object = datamanager.read_file
            reads = []

            def change_row_during_read(*args, **kwargs):
                reads.append(args)
                compressed = read_object(*args, **kwargs)
                with runtime(dsn, 'prophet', passwords) as conn:
                    conn.execute("""UPDATE prophet.forecast_artifact SET model_info='{"changed":true}'
                        WHERE run_id=%s""", (bad,))
                return compressed

            with monkeypatch.context() as concurrent:
                concurrent.setattr(datamanager, 'read_file', change_row_during_read)
                assert (await artifact_storage.run(args)) == 1
                assert len(reads) == 1
            summary = json.loads(capsys.readouterr().out)
            assert (summary['migrated'], summary['skipped'], summary['remaining']) == (0, 1, 2)

            with monkeypatch.context() as retry:
                reads.clear()

                def count_reads(*args, **kwargs):
                    reads.append(args)
                    return read_object(*args, **kwargs)

                retry.setattr(datamanager, 'read_file', count_reads)
                assert (await artifact_storage.run(args)) == 1
                assert len(reads) == 1
            summary = json.loads(capsys.readouterr().out)
            assert (summary['migrated'], summary['failed'], summary['remaining']) == (1, 0, 1)
            with runtime(dsn, 'prophet', passwords) as conn:
                assert conn.execute("""SELECT model_info FROM prophet.forecast_artifact
                    WHERE run_id=%s""", (bad,)).fetchone() == ({'changed': True},)
            await running.finish()
            assert (await artifact_storage.run(args)) == 0
            assert json.loads(capsys.readouterr().out)['migrated'] == 1
            assert (await artifact_storage.run(args)) == 0
            assert json.loads(capsys.readouterr().out) == {
                'migrated': 0, 'skipped': 0, 'failed': 0, 'deferred': 0, 'remaining': 0, 'remaining_bytes': 0,
            }
    finally:
        for run_id in (*finished, running.run_id):
            forecast_s3.delete_object(Bucket='argus-private', Key=f'prophet/forecasts/dst/{run_id}/dst_quantile.csv.gz')


async def test_verification_continues_after_missing_forecast_object(recorder_setup, forecast_s3, monkeypatch, caplog):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    old = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(old, issue=(now - timedelta(hours=5)).isoformat())
    unavailable = await old.finish()
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute("""UPDATE prophet.forecast_artifact SET csv_gzip=NULL,object_key=%s WHERE run_id=%s""",
                     (f'prophet/forecasts/dst/{old.run_id}/dst_quantile.csv.gz', old.run_id))
    issue = now - timedelta(hours=3)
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


@pytest.mark.parametrize('published', [False, True])
async def test_unreadable_failed_artifact_is_deferred_only_without_a_release(
    recorder_setup, monkeypatch, capsys, published,
):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    monkeypatch.setattr(common_config, '_config', None)
    run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(run)
    await run.finish(error=None if published else ValueError('Legacy run failed'))
    damaged = b'invalid gzip'
    with runtime(dsn, 'prophet', passwords) as conn:
        if published:
            conn.execute("UPDATE prophet.forecast_run SET status='failed' WHERE id=%s", (run.run_id,))
        conn.execute('UPDATE prophet.forecast_artifact SET csv_gzip=%s,issue_time=NULL WHERE run_id=%s',
                     (damaged, run.run_id))

    assert await backfill_artifact_issue_time.run(Namespace()) == int(published)
    monkeypatch.setenv('PROPHET_ARTIFACT_STORAGE', 's3')
    assert await artifact_storage.run(Namespace(batch=1, dry_run=False)) == int(published)
    assert json.loads(capsys.readouterr().out) == {
        'migrated': 0, 'skipped': 0, 'failed': int(published), 'deferred': int(not published),
        'remaining': 1, 'remaining_bytes': len(damaged),
    }
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT csv_gzip,object_key,issue_time FROM prophet.forecast_artifact').fetchone() == (
            damaged, None, None,
        )


async def test_large_event_report_migrates_and_can_be_read(recorder_setup, forecast_s3, monkeypatch, capsys):
    dsn, passwords, config, writer = recorder_setup
    monkeypatch.setenv('ARGUS_WORKDIR', str(config.workdir))
    monkeypatch.setenv('PROPHET_ARTIFACT_STORAGE', 's3')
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
    old = await RunRecorder.begin(product, 'manual', config, writer=writer)
    await old.finish(error=ValueError('Legacy run failed'))
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute("""INSERT INTO prophet.forecast_artifact
            (run_id,name,status,created_at,csv_gzip,sha256,row_count,columns,model_info)
            VALUES (%s,%s,'stored',now(),%s,%s,1,%s,'{}')""",
            (old.run_id, name, compressed, hashlib.sha256(content).hexdigest(), Jsonb(columns)))
    fresh = await RunRecorder.begin(product, 'manual', config, writer=writer)
    old_key, fresh_key = (f'prophet/forecasts/{product}/{run_id}/{name}.csv.gz'
                          for run_id in (old.run_id, fresh.run_id))
    try:
        with monkeypatch.context() as storage:
            storage.setattr(datamanager, 's3_client', forecast_s3)
            assert await artifact_storage.run(Namespace(batch=1, dry_run=False)) == 0
            result = json.loads(capsys.readouterr().out)
            assert (result['migrated'], result['remaining']) == (1, 0)
            await fresh.store(name, content, {}, 1, columns)
            await fresh.finish()
        with runtime(dsn, 'prophet', passwords) as conn:
            assert conn.execute("""SELECT object_key,issue_time,csv_gzip FROM prophet.forecast_artifact
                WHERE run_id=%s""", (old.run_id,)).fetchone() == (old_key, issue, None)
        assert datamanager.read_file('argus-private', old_key) == compressed
        assert await summary.read_event_forecast() == report
    finally:
        for key in (old_key, fresh_key):
            forecast_s3.delete_object(Bucket='argus-private', Key=key)
