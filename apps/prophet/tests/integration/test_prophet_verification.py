"""Verify published releases against deterministic observation inputs."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from common.schemas.forecast_release import PREDICTION_COLUMNS
from prophet.db.session import get_db_session
from prophet.services import verification
from prophet.services.releases.recording import RunRecorder
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from .storage import recorder_database, recorder_setup, store_product

__all__ = ['recorder_database', 'recorder_setup']

pytestmark = pytest.mark.anyio
QUANTILE = 'plasma_speed_quantile'


async def read_report(artifact=QUANTILE):
    async with get_db_session() as session:
        return await session.scalar(text('SELECT report FROM forecast_verification WHERE artifact=:artifact'),
                                    {'artifact': artifact})


async def replace_report(report):
    async with get_db_session() as session, session.begin():
        await session.execute(text('UPDATE forecast_verification SET report=:report WHERE artifact=:artifact')
                              .bindparams(bindparam('report', type_=JSONB)),
                              {'report': report, 'artifact': QUANTILE})


async def test_complete_releases_are_skipped_and_incomplete_evidence_is_retried(recorder_setup, monkeypatch):
    _, _, config, writer = recorder_setup
    now = datetime.now(UTC).replace(hour=1, minute=30, second=0, microsecond=0)
    issue = now.replace(hour=23, minute=0) - timedelta(days=6)
    run = await RunRecorder.begin('solar-wind-speed', 'manual', config, writer=writer)
    for artifact in (QUANTILE, 'plasma_speed_threshold'):
        columns = ['issue_time', 'valid_time', 'lead_hours', *PREDICTION_COLUMNS[artifact]]
        lines = [','.join(columns)]
        for lead in (1, 2, 120):
            lines.append(','.join([issue.isoformat(), (issue + timedelta(hours=lead)).isoformat(), str(lead),
                                   *('0' for _ in PREDICTION_COLUMNS[artifact])]))
        await run.store(artifact, ('\n'.join(lines) + '\n').encode(), {'sha256': 'test-model'}, 3, columns)
    release = await run.finish()

    truth = {'source': verification.OBSERVATION_SOURCE, 'status': 'provisional', 'points': [
        {'valid_time': (issue + timedelta(hours=120)).isoformat(), 'metric': 'v',
         'value': 400., 'sample_count': None}]}
    targets = Mock(return_value=truth)
    read_release = AsyncMock(wraps=verification.read_release)
    monkeypatch.setattr(verification, 'read_targets', targets)
    monkeypatch.setattr(verification, 'read_release', read_release)

    first = await verification.verify(now=now, writer=writer)
    assert first['products']['solar-wind-speed'][QUANTILE] == {
        'total': 3, 'verified': 1, 'missing': 2, 'pending': 0}
    day = issue.replace(hour=0)
    assert first['days'] == [day.date().isoformat()]
    targets.assert_called_once_with(day, day + timedelta(days=6, hours=1))
    read_release.assert_awaited_once_with('solar-wind-speed', release.release_id)
    initial = await read_report()

    truth['points'][0]['value'] = 450.
    read_release.reset_mock()
    targets.reset_mock()
    repeated = await verification.verify(now=now, writer=writer)
    assert repeated['status'] == 'up_to_date'
    assert repeated['days'] == []
    read_release.assert_not_awaited()
    targets.assert_not_called()
    assert await read_report() == initial

    incomplete = {**initial, 'counts': {**initial['counts'], 'pending': 1},
                  'pairs': [{**pair, 'state': 'pending'} for pair in initial['pairs']]}
    await replace_report(incomplete)
    retried = await verification.verify(now=now, writer=writer)
    assert retried['releases'] == 1
    updated = await read_report()
    assert updated['evidence_sha256'] != initial['evidence_sha256']
    assert updated['forecast_sha256'] == initial['forecast_sha256']
    assert updated['counts']['pending'] == 0
    report = await verification.verification_report('solar-wind-speed')
    quantiles = next(group for group in report['groups'] if group['artifact'] == QUANTILE)
    assert quantiles['tables']['regression.csv'][0]['mae'] == 450.

    for stale in ({'protocol': 'old'}, {'forecast_sha256': 'old'}, {'counts': {}}):
        await replace_report({**updated, **stale})
        read_release.reset_mock()
        await verification.verify(now=now, writer=writer)
        read_release.assert_awaited_once_with('solar-wind-speed', release.release_id)
        assert await read_report() == updated

    # A formerly observed hour still contributes when reprocessing after Clio expiry.
    truth['points'] = []
    await replace_report({**updated, 'protocol': 'old'})
    monkeypatch.setattr(verification, 'load_config', lambda: SimpleNamespace(verification_days=90))
    await verification.verify(now=now + timedelta(days=61), writer=writer)
    expired = await read_report()
    assert expired['pairs'][-1]['value'] == 450.
    assert expired['pairs'][-1]['sample_count'] is None

    legacy = {**incomplete, 'source': verification.LEGACY_OBSERVATION_SOURCE, 'protocol': 'old'}
    await replace_report(legacy)
    read_release.reset_mock()
    await verification.verify(now=now, writer=writer)
    read_release.assert_not_awaited()
    assert await read_report() == legacy


async def test_verification_resumes_missed_days_oldest_first(recorder_setup, monkeypatch):
    _, _, config, writer = recorder_setup
    now = datetime.now(UTC).replace(hour=1, minute=30, second=0, microsecond=0)
    boundary = now.replace(hour=0, minute=0) - timedelta(days=5)
    oldest = boundary - timedelta(days=2)
    recent = boundary - timedelta(days=1)
    releases = []
    for issue in (oldest, recent, boundary):
        run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
        await store_product(run, issue=issue.isoformat())
        releases.append((await run.finish()).release_id)

    truth = {'source': verification.OBSERVATION_SOURCE, 'status': 'provisional', 'points': []}
    ticks = 0

    def read_targets(start, end, **kwargs):
        nonlocal ticks
        if start == recent:
            ticks = 2
        return truth

    targets = Mock(side_effect=read_targets)
    read_release = AsyncMock(wraps=verification.read_release)
    monkeypatch.setattr(verification, 'read_targets', targets)
    monkeypatch.setattr(verification, 'read_release', read_release)
    monkeypatch.setattr(verification, 'monotonic', lambda: ticks)

    with pytest.raises(TimeoutError, match='configured time budget'):
        await verification.verify('dst', now=now, writer=writer, deadline=1)
    read_release.assert_awaited_once_with('dst', releases[0])
    assert [entry.args[0] for entry in targets.call_args_list] == [oldest, recent]

    targets.side_effect = None
    targets.return_value = truth
    targets.reset_mock()
    read_release.reset_mock()
    result = await verification.verify('dst', now=now, writer=writer)
    assert result['days'] == [recent.date().isoformat()]
    assert read_release.await_args_list == [call('dst', releases[1])]
    targets.assert_called_once_with(recent, recent + timedelta(days=6, hours=1))
