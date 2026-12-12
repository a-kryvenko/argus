

"""Uses the explicitly configured disposable PostgreSQL server, never production."""
import gzip
import hashlib
from argparse import Namespace
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from clio_contracts.observation import Observation
from forecast.inputs import ForecastInputs
from prophet.commands import backfill_artifact_issue_time
from prophet.services.releases.publication import (
    ReleaseNotFound,
    backfill_issue_times,
    read_release,
)
from prophet.services.releases.recording import RunRecorder

from tests.support.database import ROOT, database, runtime

from .storage import recorder_database, recorder_setup, store_product

__all__ = ['database', 'recorder_database', 'recorder_setup']


@pytest.mark.parametrize(('speed_available', 'speed_integrated'), [(True, None), (True, 650), (False, None)])
async def test_cme_arrival_and_speed_snapshot_release_roundtrip(recorder_setup, speed_available, speed_integrated):
    import csv
    import io
    import json
    from uuid import uuid4

    from clio_contracts.solar_wind_events import EventInputs, SolarWindEvent, SourcePoll
    from common.schemas.solar_wind_events import SolarWindEventForecast
    from prophet.services.events.calculation import calculate
    dsn, passwords, config, writer = recorder_setup
    now = datetime(2026, 10, 13, 12, tzinfo=UTC)
    rows = [{'activityID': 'cme1', 'startTime': '2026-10-13T00:00Z', 'cmeAnalyses': [{
        'isMostAccurate': True, 'featureCode': 'LE', 'time21_5': '2026-10-13T03:00Z', 'speed': 900,
        'latitude': 0, 'longitude': 5, 'halfAngle': 45, 'submissionTime': '2026-10-13T04:00Z'}]}]
    poll = SourcePoll(endpoint='CME', poll_id=uuid4(), received_at=now,
        sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(), request_start=now-timedelta(days=30),
        request_end=now, records=rows)
    arrival = now + timedelta(hours=24)
    simulations = [{'cmeInputs': [{'CMEID': 'cme1'}], 'link': 'enlil-run1',
        'modelCompletionTime': (now-timedelta(hours=1)).isoformat(),
        'estimatedShockArrivalTime': arrival.isoformat()}]
    enlil_poll = SourcePoll(endpoint='WSAEnlilSimulations', poll_id=uuid4(), received_at=now,
        sha256=hashlib.sha256(json.dumps(simulations).encode()).hexdigest(),
        request_start=now-timedelta(days=30), request_end=now, records=simulations)
    inputs = ForecastInputs(as_of=now, read_at=now, observations=Observation(points=[]),
        solar_wind_events=EventInputs(read_at=now, polls=[poll, enlil_poll], events=[SolarWindEvent(event_id='cme1', kind='cme', status='predicted_hit', source='DONKI/WSA-ENLIL', source_ids=['cme1'], available_at=now, arrival_at=arrival, arrival_target='Earth', model_completed_at=now-timedelta(hours=1), initial_speed_km_s=900, simulation_id='enlil-run1')]))
    run = (await RunRecorder.begin('solar-wind-events', 'manual', config, writer=writer))
    (await run.snapshot(inputs))
    speed = {'model_version': 'cme-speed-v2', 'state': 'available', 'model_sha256': 'a'*64,
        'points': [{'valid_time': arrival, 'speed_background': 400, 'speed_nominal': 800,
            'speed_early': 600, 'speed_late': 400, 'scenario_lower': 400, 'scenario_upper': 1000}]}
    if speed_integrated is not None:
        speed['points'][0]['speed_integrated'] = speed_integrated

    def speed_calculator(events):
        assert len(events) == 1 and events[0].arrival_at == arrival
        return speed

    artifact = calculate(inputs, speed_calculator=speed_calculator if speed_available else None)[0]
    (await run.store(artifact.name, artifact.content, artifact.model_info, artifact.row_count, artifact.columns))
    (await run.finish())
    release = (await read_release('solar-wind-events'))
    assert release.run_id == run.run_id
    assert release.artifacts[0].csv_text.encode() == artifact.content
    row = next(csv.DictReader(io.StringIO(release.artifacts[0].csv_text)))
    report = SolarWindEventForecast.model_validate_json(row['report_json'])
    assert report.model_version == 'solar-wind-events-v4'
    assert report.cme_ensembles == [] and report.hss_forecasts == []
    assert report.source_status['DBEM']['state'] == 'disabled'
    assert report.source_status['CME']['poll_id'] == str(poll.poll_id)
    assert report.source_status['WSAEnlilSimulations']['sha256'] == enlil_poll.sha256
    assert report.events[0].event_id == 'cme1'
    assert report.events[0].status == 'predicted_hit'
    assert report.events[0].arrival_at == arrival
    assert report.cme_speed.state == ('available' if speed_available else 'unavailable')
    if speed_available:
        assert report.cme_speed.model_dump(mode='json')['points'] == [
            {**speed['points'][0], 'valid_time': arrival.isoformat().replace('+00:00', 'Z'),
             'speed_integrated': speed_integrated}]
        assert report.cme_speed.model_sha256 == speed['model_sha256']
        assert report.cme_speed.scenario_kind == 'conditional_scenarios_not_quantiles'
    else:
        assert report.cme_speed.points == []
    with runtime(dsn, 'prophet', passwords) as conn:
        snapshot = conn.execute('SELECT input_snapshot FROM prophet.forecast_run WHERE id=%s',
                                (run.run_id,)).fetchone()[0]
        assert snapshot['solar_wind_events'] == inputs.model_dump(mode='json')['solar_wind_events']


async def test_snapshot_bytes_publication_and_role_boundary(recorder_setup):
    dsn, passwords, config, writer = recorder_setup
    run = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    now = datetime.now(UTC)
    inputs = ForecastInputs(as_of=now, read_at=now, observations=Observation(points=[]))
    (await run.snapshot(inputs))
    with pytest.raises(RuntimeError, match='once'):
        (await run.snapshot(inputs))
    content = (await store_product(run)).encode('utf-8')
    (await run.finish())
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s', (run.run_id,)).fetchone()[0] == 'succeeded'
        blob, digest = conn.execute('SELECT csv_gzip,sha256 FROM prophet.forecast_artifact WHERE run_id=%s', (run.run_id,)).fetchone()
        assert gzip.decompress(blob) == content and digest == hashlib.sha256(content).hexdigest()
        assert conn.execute("SELECT to_regclass('prophet.forecast_export')").fetchone()[0] is None
        assert not conn.execute("SELECT 1 FROM information_schema.columns WHERE table_schema='prophet' AND table_name='forecast_artifact' AND column_name='csv_written_at'").fetchone()
        for table in ('clio.measurement', 'api.dashboard_user'):
            with pytest.raises(psycopg.errors.UndefinedTable):
                conn.execute(f'SELECT * FROM {table}')
    for domain in ('api', 'clio'):
        with runtime(dsn, domain, passwords) as conn, pytest.raises(psycopg.errors.UndefinedTable):
            conn.execute('SELECT * FROM prophet.forecast_run')
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT count(*) FROM prophet.forecast_release WHERE run_id=%s',
                            (run.run_id,)).fetchone()[0] == 1
    assert (await read_release('dst')).artifacts[0].csv_text.encode('utf-8') == content


async def test_publication_reads_only_artifact_metadata(recorder_setup):
    dsn, passwords, config, writer = recorder_setup
    run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(run)
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute('UPDATE prophet.forecast_artifact SET csv_gzip=%s WHERE run_id=%s', (b'invalid gzip', run.run_id))
    published = await run.finish()
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT issue_time FROM prophet.forecast_release WHERE id=%s',
                            (published.release_id,)).fetchone() == (datetime(2026, 9, 13, tzinfo=UTC),)
    with pytest.raises(gzip.BadGzipFile):
        await read_release('dst', published.release_id)


async def test_legacy_issue_time_backfill_is_repeatable(recorder_setup):
    dsn, passwords, config, writer = recorder_setup
    run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(run)
    failed = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(failed)
    await failed.finish(error=ValueError('Run failed after storing a valid artifact'))
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute('UPDATE prophet.forecast_artifact SET issue_time=NULL WHERE run_id=ANY(%s)',
                     ([run.run_id, failed.run_id],))
    assert await backfill_issue_times() == (2, 0, 0)
    assert await backfill_artifact_issue_time.run(Namespace()) == 0
    published = await run.finish()
    assert (await read_release('dst', published.release_id)).issue_time == datetime(2026, 9, 13, tzinfo=UTC)


async def test_interrupted_and_failed_runs_are_preserved(recorder_setup):
    dsn, passwords, config, writer = recorder_setup
    first = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    from prophet.db.locks import recover_interrupted
    (await recover_interrupted(writer))
    second = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    (await second.finish(error=ValueError('bad model')))
    with runtime(dsn, 'prophet', passwords) as conn:
        rows = dict(conn.execute('SELECT id,status FROM prophet.forecast_run').fetchall())
        assert rows[first.run_id] == 'interrupted'
        assert rows[second.run_id] == 'failed'


async def test_shutdown_attempt_is_recorded_as_interrupted(recorder_setup):
    from prophet.execution import ShutdownRequested
    dsn, passwords, config, writer = recorder_setup
    run = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    (await run.finish(error=ShutdownRequested('deadline')))
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s',
                            (run.run_id,)).fetchone()[0] == 'interrupted'


@pytest.mark.parametrize('age_days', [6, 7, 8, 100])
async def test_cleanup_expires_only_details_and_preserves_forecast_accuracy_history(recorder_setup, age_days):
    from prophet.services.releases.retention import cleanup
    from psycopg.types.json import Jsonb
    dsn, passwords, config, writer = recorder_setup
    now = datetime.now(UTC)
    old = now - timedelta(days=age_days)
    inputs = ForecastInputs(as_of=old, read_at=old, observations=Observation(points=[]))
    first = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await first.snapshot(inputs)
    await store_product(first)
    await first.finish()
    first_release = await read_release('dst')
    current = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await current.snapshot(inputs)
    await store_product(current)
    await current.finish()
    latest = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await latest.snapshot(inputs)
    await latest.finish(error=ValueError('test failure'))
    report = {'accuracy': 'retained'}
    ids = [run.run_id for run in (first, current, latest)]
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute('INSERT INTO prophet.forecast_verification VALUES (%s,%s,%s,%s)',
                     (first_release.release_id, 'dst_quantile', old, Jsonb(report)))
        conn.execute('UPDATE prophet.forecast_run SET started_at=%s,finished_at=%s WHERE id=ANY(%s)',
                     (old, old, ids))
    expired = age_days > 7
    preview = await cleanup(now=now)
    assert preview['details'] == (3 if expired else 0)
    assert not preview['applied']
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT count(*) FROM prophet.forecast_run WHERE input_snapshot IS NOT NULL').fetchone()[0] == 3
    result = await cleanup(apply=True, writer=writer, now=now)
    assert result['details'] == preview['details'] and result['applied']
    assert (await read_release('dst')).run_id == current.run_id
    retained = await read_release('dst', first_release.release_id)
    assert retained.artifacts == first_release.artifacts
    with runtime(dsn, 'prophet', passwords) as conn:
        rows = conn.execute('SELECT input_snapshot,input_sha256,provenance,error FROM prophet.forecast_run WHERE id=ANY(%s)', (ids,)).fetchall()
        if expired:
            assert rows == [(None, None, {}, None)] * 3
        else:
            assert all(row[0] is not None and row[1] and row[2] for row in rows)
        assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s', (latest.run_id,)).fetchone()[0] == 'failed'
        assert conn.execute('SELECT report FROM prophet.forecast_verification WHERE release_id=%s', (first_release.release_id,)).fetchone()[0] == report
    assert (await cleanup(apply=True, writer=writer, now=now))['details'] == 0


async def test_only_completed_products_publish_and_history_survives(recorder_setup):
    _, _, config, writer = recorder_setup
    first = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    (await store_product(first))
    with pytest.raises(ReleaseNotFound):
        (await read_release('dst'))
    (await first.finish())
    old = (await read_release('dst'))
    failed = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    (await store_product(failed))
    (await failed.finish(error=ValueError('model failed')))
    assert (await read_release('dst')).release_id == old.release_id
    second = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    (await store_product(second))
    (await second.finish())
    assert (await read_release('dst')).run_id == second.run_id
    assert (await read_release('dst', old.release_id)) == old
    incomplete = (await RunRecorder.begin('solar-wind-speed', 'manual', config, writer=writer))
    (await store_product(incomplete, names=('plasma_speed_quantile',)))
    with pytest.raises(ValueError, match='Incomplete'):
        (await incomplete.finish())
    (await incomplete.finish(error=ValueError('missing threshold artifact')))
    with pytest.raises(ReleaseNotFound):
        (await read_release('solar-wind-speed'))


async def test_latest_reads_and_publication_reject_delayed_run(recorder_setup):
    dsn, passwords, config, writer = recorder_setup
    first = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(first)
    await first.finish()
    delayed = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(delayed)
    current = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(current)
    await current.finish()
    current_release = await read_release('dst')
    assert current_release.run_id == current.run_id
    outcome = await delayed.finish()
    assert outcome.status == 'kept_current' and outcome.reason == 'newer_run'
    assert (await read_release('dst')) == current_release
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT count(*) FROM prophet.forecast_release WHERE run_id=%s',
                            (delayed.run_id,)).fetchone()[0] == 0
    next_run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(next_run)
    published = await next_run.finish()
    newest = await read_release('dst')
    assert published.release_id == newest.release_id
    stale = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await store_product(stale, issue='2026-09-12T00:00:00+00:00')
    outcome = await stale.finish()
    assert outcome.status == 'kept_current' and outcome.reason == 'newer_issue_time'
    assert await read_release('dst') == newest
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute("SELECT to_regclass('prophet.current_forecast')").fetchone()[0] is None
    assert newest.run_id == next_run.run_id


async def test_solar_indices_use_a_run_that_prepared_goes(recorder_setup):
    from prophet.services.solar_indices import read_solar_indices

    _, _, config, writer = recorder_setup
    now = datetime.now(UTC)
    solar = await RunRecorder.begin('solar-radiation', 'manual', config, writer=writer)
    await solar.snapshot(ForecastInputs(
        as_of=now, read_at=now, observations=Observation(points=[]),
        measurements=[{'metric': 's10', 'value': 110., 'observed_at': now}],
    ))
    dst = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    await dst.snapshot(ForecastInputs(as_of=now, read_at=now, observations=Observation(points=[])))
    data = await read_solar_indices()
    assert [(item.metric, item.value) for item in data.items] == [('s10', 110.)]


async def test_cleanup_leaves_active_run_details(recorder_setup):
    from prophet.services.releases.retention import cleanup
    dsn, passwords, config, writer = recorder_setup
    now = datetime.now(UTC)
    old = now - timedelta(days=15)
    run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
    inputs = ForecastInputs(as_of=old, read_at=old, observations=Observation(points=[]))
    await run.snapshot(inputs)
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute('UPDATE prophet.forecast_run SET started_at=%s WHERE id=%s', (old, run.run_id))
    assert (await cleanup(apply=True, writer=writer, now=now))['details'] == 0
    with runtime(dsn, 'prophet', passwords) as conn:
        snapshot, provenance = conn.execute('SELECT input_snapshot,provenance FROM prophet.forecast_run WHERE id=%s', (run.run_id,)).fetchone()
        assert snapshot == inputs.model_dump(mode='json') and provenance


async def test_legacy_publication_failure_does_not_roll_back_another_product(recorder_setup):
    dsn, passwords, config, writer = recorder_setup
    success = (await RunRecorder.begin('solar-wind-density', 'manual', config, writer=writer))
    (await store_product(success, names=('plasma_density_quantile',)))
    (await success.finish())
    failed = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    (await store_product(failed))
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute("""UPDATE prophet.forecast_artifact SET sha256=%s,issue_time=NULL
            WHERE run_id=%s""", ('0' * 64, failed.run_id))
    with pytest.raises(ValueError, match='checksum'):
        (await failed.finish())
    assert (await read_release('solar-wind-density')).run_id == success.run_id
    with pytest.raises(ReleaseNotFound):
        (await read_release('dst'))
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s', (failed.run_id,)).fetchone()[0] == 'running'


async def test_export_migration_preserves_release_bytes_on_upgrade_and_downgrade(recorder_setup):
    import importlib.util

    from alembic.migration import MigrationContext
    from alembic.operations import Operations
    from common.db.session import get_database_url
    from sqlalchemy import create_engine
    _, _, config, writer = recorder_setup
    run = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
    expected = (await store_product(run))
    (await run.finish())
    release = (await read_release('dst'))
    path = ROOT / 'apps/prophet/src/prophet/db/migrations/versions/20260918_remove_exports.py'
    spec = importlib.util.spec_from_file_location('remove_exports', path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = create_engine(get_database_url('PROPHET'), connect_args={'options': '-csearch_path=prophet,pg_catalog,pg_temp'})
    try:
        with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
            migration.downgrade()
            assert conn.exec_driver_sql('SELECT count(*) FROM forecast_export').scalar() == 1
            migration.upgrade()
    finally:
        engine.dispose()
    assert (await read_release('dst')) == release
    assert (await read_release('dst')).artifacts[0].csv_text == expected


pytestmark = pytest.mark.anyio
