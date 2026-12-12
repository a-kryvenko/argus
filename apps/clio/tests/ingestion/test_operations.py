import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from clio.config import load_observation_config
from clio.ingestion import backfill as backfill_operation
from clio.ingestion import cleanup as cleanup_operation
from clio.ingestion import collect as collection_operation
from clio.ingestion import collect_numeric as live
from clio.ingestion.file_batch import FileReport
from clio.ingestion.report import Failure, JobReport, JobStatus


def session_factory(monkeypatch, module):
    session = AsyncMock()
    context = AsyncMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr(module, 'get_db_session', lambda: context)
    return session


def test_backfill_operation_uses_all_configured_observations(monkeypatch):
    session = session_factory(monkeypatch, backfill_operation)
    config = SimpleNamespace(observations={m: load_observation_config().observations[m] for m in ('kp', 'dst', 'f10_7')})
    expected = JobReport(JobStatus.PARTIAL, failures=[Failure('dst', 'Unable to fill historical gaps')])
    backfill = AsyncMock(return_value=expected)
    monkeypatch.setattr('clio.ingestion.backfill_numeric.backfill_numeric', backfill)
    now = datetime(2026, 9, 28, 12, tzinfo=UTC)
    result = asyncio.run(backfill_operation.backfill(config, now=now))
    assert result == JobReport(JobStatus.PARTIAL, failures=[Failure('dst', 'Unable to fill historical gaps')])
    backfill.assert_awaited_once_with(session, config, list(config.observations), now=now)


def test_live_operation_returns_per_metric_failures(monkeypatch):
    session_factory(monkeypatch, live)
    config = SimpleNamespace(observations={m: load_observation_config().observations[m] for m in ('kp', 'dst')})
    result = JobReport(JobStatus.PARTIAL, failures=[Failure('kp', 'No fresh measurement')],
                       details={'downloaded_measurements': 0})
    collect = AsyncMock(return_value=result)
    monkeypatch.setattr('clio.ingestion.collect_numeric.collect_numeric', collect)
    now = datetime(2026, 9, 28, 12, tzinfo=UTC)
    report = asyncio.run(collection_operation.collect(config, ['kp'], now=now))
    assert [failure.target for failure in report.failures] == ['kp']
    assert report.details['downloaded_measurements'] == 0
    collect.assert_awaited_once_with(config, ['kp'], now=now)


@pytest.mark.parametrize('name', ['collect', 'backfill'])
def test_file_only_operations_never_open_numeric_storage(monkeypatch, name):
    from clio.ingestion import collect_files
    numeric = Mock(side_effect=AssertionError('Opened numeric session for files'))
    monkeypatch.setattr(live if name == 'collect' else backfill_operation, 'get_db_session', numeric)
    from clio.config import ClioObservations, load_observation_config
    policy = load_observation_config().observations['gong']
    files = {'gong': {'received': 0, 'retained': 1}}
    collect = AsyncMock(return_value=JobReport(details={'files': files}))
    monkeypatch.setattr(collect_files, 'collect_files', collect)
    now = datetime(2026, 9, 28, 12, tzinfo=UTC)
    config = ClioObservations(observations={'gong': policy})
    result = asyncio.run(collection_operation.collect(config, ['gong'], now=now) if name == 'collect'
                         else backfill_operation.backfill(config, now=now))
    assert result.details['files'] == files and result.details['downloaded_measurements'] == 0
    assert collect.call_args.args[1] == ['gong']
    assert collect.call_args.kwargs == {'mode': 'live' if name == 'collect' else 'backfill', 'now': now}
    numeric.assert_not_called()


def test_mixed_backfill_commits_numeric_success_and_reports_file_failure(monkeypatch):
    from clio.ingestion import collect_files as collection
    session_factory(monkeypatch, backfill_operation)
    from clio.config import ClioObservations, load_observation_config
    policies = load_observation_config().observations
    config = ClioObservations(observations={m: policies[m] for m in ('v', 'gong')})
    numeric = AsyncMock(return_value=JobReport(details={'downloaded_measurements': 1}))
    monkeypatch.setattr('clio.ingestion.backfill_numeric.backfill_numeric', numeric)
    failed = JobReport(JobStatus.PARTIAL, failures=[Failure('gong', 'Download failed')])
    monkeypatch.setattr(collection, 'collect_files', AsyncMock(return_value=failed))
    result = asyncio.run(backfill_operation.backfill(config, now=datetime(2026, 9, 28, tzinfo=UTC)))
    assert numeric.call_args.args[2] == ['v']
    assert result.status == JobStatus.PARTIAL
    assert result.failures == failed.failures
    assert result.details['downloaded_measurements'] == 1


@pytest.mark.parametrize('name', ['collect', 'backfill'])
@pytest.mark.parametrize('selected', [None, ['aia_171_nrt']])
def test_common_operations_dispatch_configured_sdo_observations(monkeypatch, name, selected):
    from clio.config import ClioObservations, load_observation_config
    from clio.ingestion import collect_files
    from clio.ingestion.extras import donki
    config = ClioObservations(observations={'aia_171_nrt': load_observation_config().observations['aia_171_nrt']},
                              solar_wind_events={'enabled': True})
    monkeypatch.setattr(live if name == 'collect' else backfill_operation, 'get_db_session', Mock(side_effect=AssertionError('numeric storage')))
    donki_collect = AsyncMock()
    monkeypatch.setattr(donki, 'collect', donki_collect)
    dispatch = AsyncMock(return_value=FileReport(received=1))
    monkeypatch.setattr(collect_files, 'collect_observation', dispatch)
    now = datetime(2026, 10, 4, tzinfo=UTC)
    result = asyncio.run(collection_operation.collect(config, selected, now=now) if name == 'collect'
                         else backfill_operation.backfill(config, now=now))
    assert result.details['files']['aia_171_nrt']['received'] == 1
    dispatch.assert_awaited_once_with(config, 'aia_171_nrt', mode='live' if name == 'collect' else 'backfill', now=now)
    donki_collect.assert_not_awaited()


@pytest.mark.parametrize('status', list(JobStatus))
def test_donki_job_reports_collector_status(monkeypatch, status):
    from clio.ingestion.extras import donki
    from clio.scheduler.jobs import run_donki
    policy = load_observation_config().solar_wind_events
    result = JobReport(status, failures=[Failure('CME', 'Timeout')] if status == JobStatus.PARTIAL else [])
    donki_collect = AsyncMock(return_value=result)
    monkeypatch.setattr(donki, 'collect', donki_collect)
    assert asyncio.run(run_donki(policy)) == result
    assert donki_collect.call_args.args == (policy,)


def test_cleanup_expires_numeric_data_and_runs_file_retention(monkeypatch):
    from clio.config import ClioObservations
    session = session_factory(monkeypatch, cleanup_operation)
    session.execute.return_value = Mock(rowcount=3)
    config = ClioObservations(observations={},
                              retention={'live_days': 8, 'normalized_days': 90})
    now = datetime(2026, 10, 27, tzinfo=UTC)
    result = asyncio.run(cleanup_operation.cleanup(config, now)).details
    assert result['live_removed'] == result['normalized_removed'] == 3
    assert result['files'] == {}
    from datetime import timedelta
    live_delete, hourly_delete = [call.args[0].compile() for call in session.execute.call_args_list]
    assert live_delete.params['observed_at_1'] == now - timedelta(days=8)
    assert hourly_delete.params['observed_at_1'] == now - timedelta(days=90)
    assert 'omni.hourly' in live_delete.params['source_product_1']
    assert 'swpc.rtsw_mag' in live_delete.params['source_product_1']
    session.commit.assert_awaited_once()


@pytest.mark.parametrize('mode,source', [('live', 'gong.live'), ('backfill', 'gong.archive')])
@pytest.mark.parametrize('status', ['partial', 'busy'])
def test_file_collection_uses_configured_source_and_preserves_outcome(monkeypatch, mode, source, status):
    from clio.config import ClioObservations, load_observation_config
    from clio.ingestion.collect_files import collect_files
    from clio.ingestion.extras import gong
    config = ClioObservations(observations={'gong': load_observation_config().observations['gong']})
    report = FileReport(JobStatus(status), failed=int(status == 'partial'))
    collect = AsyncMock(return_value=report)
    monkeypatch.setattr(gong, 'collect', collect)
    now = datetime(2026, 10, 4, tzinfo=UTC)
    result = asyncio.run(collect_files(config, ['gong'], mode=mode, now=now))
    assert result.status == status
    assert [failure.target for failure in result.failures] == (['gong'] if status == 'partial' else [])
    assert result.details['files']['gong'] == report.details()
    collect.assert_awaited_once_with(config.observations['gong'], source=source, mode=mode, now=now)
