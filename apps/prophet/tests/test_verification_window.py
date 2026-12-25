import asyncio
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from time import monotonic
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call
from zoneinfo import ZoneInfo

import pytest
from prophet.config import ProphetConfig, load_config
from prophet.services import verification, verification_summary


@pytest.mark.parametrize(('minute', 'days'), [(59, 6), (60, 5)])
def test_maturity_waits_for_the_last_target_hour_in_utc(minute, days):
    midnight = datetime(2026, 12, 4, tzinfo=UTC)
    now = midnight + timedelta(minutes=minute)
    assert verification.mature_until(now) == midnight - timedelta(days=days)


@pytest.mark.parametrize('utc', ['2026-03-30T00:30:00+00:00', '2026-10-26T01:30:00+00:00'])
def test_maturity_uses_elapsed_hours_across_dst_transitions(utc):
    now = datetime.fromisoformat(utc)
    warsaw = now.astimezone(ZoneInfo('Europe/Warsaw'))
    assert verification.mature_until(warsaw) == verification.mature_until(now)


@pytest.mark.anyio
@pytest.mark.parametrize('days', [14, 30])
async def test_verification_uses_configured_window(monkeypatch, days):
    from common import config

    monkeypatch.setattr(config, 'get_config', lambda: SimpleNamespace(
        project_config={'prophet': {'verification_days': days}}))
    assert load_config().verification_days == days
    rows = Mock()
    rows.all.return_value = []
    session = Mock(execute=AsyncMock(return_value=rows))
    session.begin.return_value = nullcontext()
    monkeypatch.setattr(verification, 'get_db_session', lambda: nullcontext(session))
    now = datetime(2026, 10, 27, tzinfo=UTC)
    start = now - timedelta(days=days)

    result = await verification.verify('dst', writer=None, now=now)
    assert result['from'] == start.isoformat()
    assert result['status'] == 'up_to_date'
    assert session.execute.call_args.args[1]['start'] == start


@pytest.mark.anyio
@pytest.mark.parametrize('days', [14, 30])
async def test_summary_reads_releases_whose_published_hours_enter_the_window(monkeypatch, days):
    from common.db import session as common_session

    rows = Mock()
    rows.mappings.return_value.all.return_value = []
    session = Mock(execute=AsyncMock(return_value=rows))
    session.begin.side_effect = nullcontext
    monkeypatch.setattr(common_session, 'dispose_engine', AsyncMock())
    monkeypatch.setattr(verification_summary, 'get_db_session', lambda: nullcontext(session))
    monkeypatch.setattr(verification_summary, 'load_config', lambda: ProphetConfig(verification_days=days))
    monkeypatch.setattr(verification_summary, 'execute', lambda target, *args, timeout_seconds: target(*args))
    now = datetime(2026, 10, 27, tzinfo=UTC)

    count = await verification_summary.publish_verification_summary(now=now, deadline=monotonic() + 30)

    queries = [item.args[1] for item in session.execute.call_args_list
               if len(item.args) > 1 and isinstance(item.args[1], dict)]
    assert len(queries) == count > 0
    assert {query['start'] for query in queries} == {now - timedelta(days=days, hours=96)}


@pytest.mark.anyio
async def test_verification_budget_includes_file_lock_and_releases_writer_locks(monkeypatch, tmp_path):
    from common import config
    from prophet.commands import verification as command
    from prophet.db import locks
    from prophet.services.heavy_task import heavy_task

    acquired = []
    released = []

    @asynccontextmanager
    async def writer_lock(key):
        acquired.append(key)
        try:
            yield object()
        finally:
            released.append(key)

    verify = AsyncMock()
    monkeypatch.setattr(verification, 'verify', verify)
    monkeypatch.setattr(locks, 'writer_lock', writer_lock)
    monkeypatch.setattr(config, 'get_config', lambda: SimpleNamespace(data_root=tmp_path))
    monkeypatch.setattr('prophet.config.load_config', lambda: SimpleNamespace(verification_timeout_seconds=0.05))
    with heavy_task(tmp_path), pytest.raises(TimeoutError):
        await command.run(SimpleNamespace(product='dst'))

    assert acquired == [locks.GENERATION_LOCK, locks.VERIFICATION_LOCK]
    assert released == acquired[::-1]
    verify.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize('expires', [False, True])
async def test_verification_timeout_leaves_time_to_release_writer(monkeypatch, expires):
    from prophet.commands import verification as command
    from prophet.db import locks

    writer = object()
    released = asyncio.Event()

    @asynccontextmanager
    async def writer_lock():
        try:
            yield writer
        finally:
            await asyncio.sleep(0.06)
            released.set()

    async def verify(product, *, writer, deadline):
        if expires:
            await asyncio.Event().wait()
        return {'status': 'ok'}

    monkeypatch.setattr(locks, 'verification_lock', writer_lock)
    monkeypatch.setattr(verification, 'verify', verify)
    monkeypatch.setattr('prophet.config.load_config', lambda: SimpleNamespace(verification_timeout_seconds=0.05))
    args = SimpleNamespace(product='dst')
    if expires:
        with pytest.raises(TimeoutError, match='Forecast verification for dst exceeded 0.05s') as error:
            await command.run(args)
        assert error.value.__suppress_context__
    else:
        await command.run(args)
    assert released.is_set()


@pytest.mark.anyio
async def test_verification_reuses_scores_until_evidence_changes(monkeypatch):
    from forecast.predictions import PREDICTION_COLUMNS

    now = datetime(2026, 12, 4, 12, tzinfo=UTC)
    day = datetime(2026, 11, 28, tzinfo=UTC)
    issue = day.isoformat()
    valid = (day + timedelta(hours=1)).isoformat()
    name = 'dst_quantile'
    columns = ','.join(('issue_time', 'valid_time', 'lead_hours', *PREDICTION_COLUMNS[name]))
    artifact = SimpleNamespace(name=name, sha256='forecast', model_info={},
                               csv_text=f'{columns}\n{issue},{valid},1,0,0,0\n')
    truth = {'source': verification.OBSERVATION_SOURCE, 'status': 'provisional', 'points': [
        {'valid_time': valid, 'metric': 'dst', 'value': -5., 'sample_count': None},
    ]}
    releases = Mock()
    releases.all.return_value = [('dst', 'release', day)]
    session = Mock(execute=AsyncMock(return_value=releases), scalar=AsyncMock(return_value=None))
    session.begin.return_value = nullcontext()
    score = Mock(wraps=verification.score)
    monkeypatch.setattr(verification, 'get_db_session', lambda: nullcontext(session))
    monkeypatch.setattr(verification, 'transaction', lambda writer: nullcontext(session))
    monkeypatch.setattr(verification, 'read_release', AsyncMock(return_value=SimpleNamespace(artifacts=[artifact])))
    monkeypatch.setattr(verification, 'read_targets', Mock(return_value=truth))
    monkeypatch.setattr(verification, 'score', score)
    monkeypatch.setattr(verification, 'load_config', ProphetConfig)

    first = await verification.verify('dst', writer=None, now=now)
    verification.read_targets.assert_called_once_with(day, day + timedelta(days=6, hours=1))
    assert first['days'] == ['2026-11-28']
    original = session.execute.call_args.args[1]['report']
    session.scalar.return_value = original
    repeated = await verification.verify('dst', writer=None, now=now)
    assert first == repeated
    assert session.execute.call_args.args[1]['report'] == original
    assert score.call_count == 1

    truth['points'][0]['value'] = -10.
    await verification.verify('dst', writer=None, now=now)
    revised = session.execute.call_args.args[1]['report']
    assert score.call_count == 2
    assert revised['evidence_sha256'] != original['evidence_sha256']
    assert revised['tables']['regression.csv'][0]['mae'] == 10.

    session.scalar.return_value = revised
    truth['points'].clear()
    monkeypatch.setattr(verification, 'load_config', lambda: ProphetConfig(verification_refresh_days=6))
    await verification.verify('dst', writer=None, now=now)
    assert verification.read_targets.call_args.args[0] == now - timedelta(days=6)
    assert session.execute.call_args.args[1]['report']['pairs'] == revised['pairs']


@pytest.mark.anyio
@pytest.mark.parametrize('leads', [(1, 128), (1, 128, 140)])
async def test_verification_waits_for_and_reads_actual_target_hours(monkeypatch, leads):
    from forecast.predictions import PREDICTION_COLUMNS

    day = datetime(2026, 11, 28, tzinfo=UTC)
    issue = day + timedelta(hours=23)
    now = datetime(2026, 12, 4, 12, tzinfo=UTC)
    initial_end = datetime(2026, 12, 4, 1, tzinfo=UTC)
    target_end = issue + timedelta(hours=max(leads) + 1)
    name = 'dst_quantile'
    columns = ','.join(('issue_time', 'valid_time', 'lead_hours', *PREDICTION_COLUMNS[name]))
    target_times = {lead: issue + timedelta(hours=lead) for lead in leads}
    lines = [f'{issue.isoformat()},{stamp.isoformat()},{lead},0,0,0' for lead, stamp in target_times.items()]
    artifact = SimpleNamespace(name=name, sha256='forecast', model_info={},
                               csv_text='\n'.join([columns, *lines]))

    def read_targets(start, end):
        return {'source': verification.OBSERVATION_SOURCE, 'status': 'provisional', 'points': [
            {'valid_time': stamp.isoformat(), 'metric': 'dst', 'value': -5., 'sample_count': None}
            for stamp in target_times.values() if start <= stamp < end
        ]}

    fetch = Mock(side_effect=read_targets)
    session = Mock(execute=AsyncMock(), scalar=AsyncMock(return_value=None))
    session.begin.return_value = nullcontext()
    monkeypatch.setattr(verification, 'get_db_session', lambda: nullcontext(session))
    monkeypatch.setattr(verification, 'pending_releases', AsyncMock(return_value=[('dst', 'release', issue)]))
    monkeypatch.setattr(verification, 'transaction', lambda writer: nullcontext(session))
    monkeypatch.setattr(verification, 'read_release', AsyncMock(return_value=SimpleNamespace(artifacts=[artifact])))
    monkeypatch.setattr(verification, 'read_targets', fetch)
    monkeypatch.setattr(verification, 'load_config', ProphetConfig)

    if target_end > now:
        deferred = await verification.verify('dst', writer=None, now=now)
        assert deferred['skipped_releases'] == 1
        session.execute.assert_not_awaited()
        fetch.assert_called_once_with(day, initial_end)
        fetch.reset_mock()
        now = target_end

    result = await verification.verify('dst', writer=None, now=now)
    assert result['skipped_releases'] == 0
    assert fetch.call_args_list == [call(day, initial_end), call(initial_end, target_end)]
    report = session.execute.call_args.args[1]['report']
    assert [(pair['lead_hours'], pair['state'], pair['value']) for pair in report['pairs']] == [
        (lead, 'verified', -5.) for lead in leads
    ]
