import asyncio
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from prophet.config import ProphetConfig, load_config
from prophet.services import verification


@pytest.mark.anyio
@pytest.mark.parametrize('days', [14, 30])
async def test_verification_and_summaries_use_configured_window(monkeypatch, days):
    from common import config

    monkeypatch.setattr(config, 'get_config', lambda: SimpleNamespace(
        project_config={'prophet': {'verification_days': days}}))
    assert load_config().verification_days == days
    rows = Mock()
    rows.all.return_value = []
    rows.mappings.return_value.all.return_value = []
    session = Mock(execute=AsyncMock(return_value=rows))
    session.begin.return_value = nullcontext()
    monkeypatch.setattr(verification, 'get_db_session', lambda: nullcontext(session))
    now = datetime(2026, 10, 27, tzinfo=UTC)
    start = now - timedelta(days=days)

    result = await verification.verify('dst', writer=None, now=now)
    assert result['from'] == start.isoformat()
    assert session.execute.call_args.args[1]['start'] == start

    report = await verification.verification_report('dst')
    assert report['days'] == days

    summary = await verification.monthly_accuracy('dst', now=now)
    assert summary.start == start
    assert session.execute.call_args.args[1]['start'] == start - timedelta(hours=96)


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
    monkeypatch.setattr('prophet.config.load_config', lambda: SimpleNamespace(
        shutdown_grace_seconds=1, verification_timeout_seconds=0.05,
    ))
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
    monkeypatch.setattr('prophet.config.load_config', lambda: SimpleNamespace(
        shutdown_grace_seconds=1, verification_timeout_seconds=0.05,
    ))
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
    from common.schemas.forecast_release import PREDICTION_COLUMNS

    now = datetime(2026, 12, 4, 12, tzinfo=UTC)
    issue = (now - timedelta(hours=2)).isoformat()
    valid = (now - timedelta(hours=1)).isoformat()
    name = 'dst_quantile'
    columns = ','.join(('issue_time', 'valid_time', 'lead_hours', *PREDICTION_COLUMNS[name]))
    artifact = SimpleNamespace(name=name, sha256='forecast', model_info={},
                               csv_text=f'{columns}\n{issue},{valid},1,0,0,0\n')
    truth = {'source': verification.OBSERVATION_SOURCE, 'status': 'provisional', 'points': [
        {'valid_time': valid, 'metric': 'dst', 'value': -5., 'sample_count': None},
    ]}
    releases = Mock()
    releases.all.return_value = [('dst', 'release')]
    session = Mock(execute=AsyncMock(return_value=releases), scalar=AsyncMock(return_value=None))
    session.begin.return_value = nullcontext()
    score = Mock(wraps=verification.score)
    monkeypatch.setattr(verification, 'get_db_session', lambda: nullcontext(session))
    monkeypatch.setattr(verification, 'transaction', lambda writer: nullcontext(session))
    monkeypatch.setattr(verification, 'read_release', AsyncMock(return_value=SimpleNamespace(artifacts=[artifact])))
    monkeypatch.setattr(verification, 'read_targets', Mock(return_value=truth))
    monkeypatch.setattr(verification, 'score', score)
    project = {
        'clio': {'observations': {}, 'retention': {'normalized_days': 2}},
    }
    monkeypatch.setattr(verification, 'get_config', lambda: SimpleNamespace(project_config=project))
    monkeypatch.setattr(verification, 'load_config', ProphetConfig)

    first = await verification.verify('dst', writer=None, now=now)
    verification.read_targets.assert_called_once_with(now - timedelta(days=2), now)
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
