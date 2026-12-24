import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from clio.backfill import main as backfill_operation
from clio.config import load_observation_config
from clio.ingestion import cleanup as cleanup_operation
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
    config = SimpleNamespace(goes_backfill_days=0,
                             observations={m: load_observation_config().observations[m] for m in ('kp', 'dst', 'f10_7')})
    expected = JobReport(JobStatus.PARTIAL, failures=[Failure('dst', 'Unable to fill historical gaps')])
    backfill = AsyncMock(return_value=expected)
    monkeypatch.setattr('clio.backfill.numeric.backfill_numeric', backfill)
    now = datetime(2026, 9, 28, 12, tzinfo=UTC)
    result = asyncio.run(backfill_operation.backfill(config, now=now))
    assert result == JobReport(JobStatus.PARTIAL, failures=[Failure('dst', 'Unable to fill historical gaps')])
    backfill.assert_awaited_once_with(session, config, list(config.observations), now=now)


def test_backfill_reports_goes_archive_alongside_observations(monkeypatch):
    from clio.config import ClioObservations
    failed = JobReport(JobStatus.PARTIAL, failures=[Failure('goes', 'Archive unavailable')])
    goes = AsyncMock(return_value=failed)
    monkeypatch.setattr('clio.backfill.goes.backfill_goes', goes)
    now = datetime(2026, 9, 28, tzinfo=UTC)
    result = asyncio.run(backfill_operation.backfill(
        ClioObservations(observations={}, goes_backfill_days=35), now=now))
    assert result.status == JobStatus.PARTIAL and result.failures == failed.failures
    goes.assert_awaited_once_with(35, now=now)


def test_mixed_backfill_commits_numeric_success_and_reports_file_failure(monkeypatch):
    from clio.ingestion import collect_files as collection
    session_factory(monkeypatch, backfill_operation)
    from clio.config import ClioObservations, load_observation_config
    policies = load_observation_config().observations
    config = ClioObservations(observations={m: policies[m] for m in ('v', 'gong')})
    numeric = AsyncMock(return_value=JobReport(details={'downloaded_measurements': 1}))
    monkeypatch.setattr('clio.backfill.numeric.backfill_numeric', numeric)
    failed = JobReport(JobStatus.PARTIAL, failures=[Failure('gong', 'Download failed')])
    monkeypatch.setattr(collection, 'collect_files', AsyncMock(return_value=failed))
    result = asyncio.run(backfill_operation.backfill(config, now=datetime(2026, 9, 28, tzinfo=UTC)))
    assert numeric.call_args.args[2] == ['v']
    assert result.status == JobStatus.PARTIAL
    assert result.failures == failed.failures
    assert result.details['downloaded_measurements'] == 1


def test_backfill_dispatches_configured_sdo_observations(monkeypatch):
    from clio.config import ClioObservations, load_observation_config
    from clio.ingestion import collect_files
    from clio.ingestion.extras import donki
    config = ClioObservations(observations={'aia_171_nrt': load_observation_config().observations['aia_171_nrt']},
                              solar_wind_events={'enabled': True})
    monkeypatch.setattr(backfill_operation, 'get_db_session', Mock(side_effect=AssertionError('numeric storage')))
    donki_collect = AsyncMock()
    monkeypatch.setattr(donki, 'collect', donki_collect)
    dispatch = AsyncMock(return_value=FileReport(received=1))
    monkeypatch.setattr(collect_files, 'collect_observation', dispatch)
    now = datetime(2026, 10, 4, tzinfo=UTC)
    result = asyncio.run(backfill_operation.backfill(config, now=now))
    assert result.details['files']['aia_171_nrt']['received'] == 1
    dispatch.assert_awaited_once_with(config, 'aia_171_nrt', now=now)
    donki_collect.assert_not_awaited()


def test_cleanup_expires_numeric_data_and_runs_file_retention(monkeypatch):
    from clio.config import ClioObservations
    session = session_factory(monkeypatch, cleanup_operation)
    files = {'expired': 0, 'files_deleted': 0, 'failed': 0}
    monkeypatch.setattr(cleanup_operation, "cleanup_files", AsyncMock(return_value=files))
    session.execute.return_value = Mock(rowcount=3)
    config = ClioObservations(observations={},
                              retention={'live_days': 8, 'normalized_days': 90})
    now = datetime(2026, 10, 27, tzinfo=UTC)
    result = asyncio.run(cleanup_operation.cleanup(config, now)).details
    assert result['live_removed'] == result['normalized_removed'] == 3
    assert result['files'] == files
    from datetime import timedelta
    live_delete, raw_delete, hourly_delete = [call.args[0].compile() for call in session.execute.call_args_list]
    assert live_delete.params['observed_at_1'] == now - timedelta(days=8)
    assert raw_delete.params['observed_at_1'] == now - timedelta(days=8)
    assert hourly_delete.params['observed_at_1'] == now - timedelta(days=90)
    assert 'omni.hourly' in live_delete.params['source_product_1']
    assert 'swpc.rtsw_mag' in live_delete.params['source_product_1']
    session.commit.assert_awaited_once()


@pytest.mark.parametrize('status', ['partial', 'busy'])
def test_file_collection_uses_configured_source_and_preserves_outcome(monkeypatch, status):
    from clio.config import ClioObservations, load_observation_config
    from clio.ingestion.collect_files import collect_files
    from clio.ingestion.extras import gong
    config = ClioObservations(observations={'gong': load_observation_config().observations['gong']})
    report = FileReport(JobStatus(status), failed=int(status == 'partial'))
    collect = AsyncMock(return_value=report)
    monkeypatch.setattr(gong, 'collect', collect)
    now = datetime(2026, 10, 4, tzinfo=UTC)
    result = asyncio.run(collect_files(config, ['gong'], now=now))
    assert result.status == status
    assert [failure.target for failure in result.failures] == (['gong'] if status == 'partial' else [])
    assert result.details['files']['gong'] == report.details()
    collect.assert_awaited_once_with(config.observations['gong'], source='gong.archive', now=now)
