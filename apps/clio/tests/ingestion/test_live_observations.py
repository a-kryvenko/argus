import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql

from clio.config import load_observation_config
from clio.ingestion import collect_numeric as loaders
from clio.ingestion import collect_numeric as live
from clio.ingestion.utils.measurements import WritePolicy, write_measurements

NOW = datetime(2026, 9, 28, 12, 0, tzinfo=UTC)


def frame(*rows):
    return pd.DataFrame(rows, columns=['metric', 'value', 'observed_at']).assign(received_at=NOW)


def policies(**sources):
    return {metric: SimpleNamespace(live_resolution_minutes=load_observation_config().observations[metric].live_resolution_minutes, sources=SimpleNamespace(live=names),
                                    freshness_minutes=load_observation_config().observations[metric].freshness_minutes) for metric, names in sources.items()}


def test_one_fetch_for_magnetic_and_plasma_with_separate_provenance():
    wind = AsyncMock(return_value=frame(('bx', -3., NOW), ('v', 450., NOW)))
    result, report = asyncio.run(live.fetch_live(['bx', 'v'], policies(bx=['mag'], v=['plasma']),
                                                {'mag': wind, 'plasma': wind}, NOW))
    wind.assert_awaited_once()
    assert result.source_product.tolist() == ['mag', 'plasma']
    assert report['failed_metrics'] == []


def test_fallback_fills_missing_slots_without_replacing_primary_values():
    primary = AsyncMock(return_value=frame(('v', 400., NOW - timedelta(hours=1)),
                                               ('n', 5., NOW)))
    fallback = AsyncMock(return_value=frame(('v', 450., NOW), ('n', 99., NOW)))
    result, report = asyncio.run(live.fetch_live(['v', 'n'], policies(v=['p', 'f'], n=['p', 'f']),
                                                {'p': primary, 'f': fallback}, NOW))
    assert result[result.metric == 'n'].value.tolist() == [5.]
    assert result[result.metric == 'v'].value.tolist() == [400., 450.]
    assert report['failed_metrics'] == []


def test_standby_protons_are_requested_only_for_stale_bands():
    metrics = ['proton_10mev', 'proton_100mev']
    primary = AsyncMock(return_value=frame(
        (metrics[0], .5, NOW - timedelta(minutes=15)), (metrics[1], .1, NOW - timedelta(minutes=20))))
    standby = AsyncMock(return_value=frame((metrics[0], 1., NOW), (metrics[1], .2, NOW)))
    sources = {'goes.protons': primary, 'goes.protons_secondary': standby}
    config = load_observation_config()
    _, report = asyncio.run(live.fetch_live(metrics, config.observations, sources, NOW))
    assert report['source_attempts'][1]['metrics'] == [metrics[1]]
    assert report['status'] == 'complete'
    standby.assert_awaited_once()

    standby.reset_mock()
    primary.return_value = frame((metrics[0], .5, NOW), (metrics[1], .1, NOW))
    _, report = asyncio.run(live.fetch_live(metrics, config.observations, sources, NOW))
    assert report['status'] == 'complete'
    standby.assert_not_awaited()


def test_shared_failure_is_not_fetched_twice_and_other_sources_succeed():
    failed = AsyncMock(side_effect=OSError('offline'))
    good = AsyncMock(return_value=frame(('dst', -70., NOW)))
    result, report = asyncio.run(live.fetch_live(['bx', 'v', 'dst'], policies(bx=['mag'], v=['plasma'], dst=['dst']),
                                                {'mag': failed, 'plasma': failed, 'dst': good}, NOW))
    failed.assert_awaited_once()
    assert result.value.tolist() == [-70.]
    assert set(report['failed_metrics']) == {'bx', 'v'}
    assert [a['error'] for a in report['source_attempts'] if 'error' in a] == ['offline', 'offline']


def test_freshness_quality_and_future_times_are_checked_per_metric():
    source = AsyncMock(return_value=frame(
        ('v', 400., NOW - timedelta(hours=1)), ('v', 500., NOW + timedelta(minutes=1)),
        ('n', -1e31, NOW), ('kp', 10., NOW), ('dst', -80., NOW - timedelta(hours=2)),
        ('f10_7', 150., NOW - timedelta(days=1))))
    metrics = ['v', 'n', 'kp', 'dst', 'f10_7']
    result, report = asyncio.run(live.fetch_live(metrics, policies(**{m: ['source'] for m in metrics}),
                                                {'source': source}, NOW))
    assert set(report['failed_metrics']) == {'v', 'n', 'kp'}
    assert result[result.metric == 'v'].value.tolist() == [400.]
    assert result[result.metric == 'dst'].value.tolist() == [-80.]


def test_independent_feeds_start_concurrently():
    async def scenario():
        ready = asyncio.Event()
        entered = []

        async def fetch(metric, start, now):
            entered.append(metric)
            if len(entered) == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), timeout=1)
            return frame((metric, 1., NOW))

        sources = {m: lambda start, now, m=m: fetch(m, start, now) for m in ('v', 'dst')}
        _, report = await live.fetch_live(['v', 'dst'], policies(v=['v'], dst=['dst']), sources, NOW)
        assert report['failed_metrics'] == []

    asyncio.run(scenario())


def test_geomagnetic_loader_returns_native_values_without_storage(monkeypatch):
    received = NOW - timedelta(minutes=1)
    fetch = Mock(return_value=pd.DataFrame({'timestamp': [NOW], 'kp': [3.33], 'ap': [18.]}))
    monkeypatch.setattr(loaders.geomagnetic, 'fetch_records', fetch)
    result = loaders.load_geomagnetic('kp', NOW - timedelta(days=1), NOW)
    fetch.assert_called_once_with('kp')
    assert result.value.tolist() == [3.33, 18.]
    assert result.received_at.min() >= NOW
    assert set(result.source_product) == {'swpc.kp'}


def test_native_error_propagates(monkeypatch):
    monkeypatch.setattr(loaders.geomagnetic, 'fetch_records', Mock(side_effect=OSError('offline')))
    with pytest.raises(OSError):
        loaders.load_geomagnetic('dst', NOW - timedelta(days=1), NOW)


def test_live_saves_partial_results_without_normalization(monkeypatch):
    config = load_observation_config()
    storage(monkeypatch)
    fetch = Mock(return_value=pd.DataFrame({'timestamp': [NOW], 'v': [450.]}))
    monkeypatch.setattr(loaders.solar_wind, 'fetch_records', fetch)
    report = asyncio.run(live.collect_numeric(config, ['v', 'n'], now=NOW))
    assert report['failed_metrics'] == ['n']
    assert report['downloaded_measurements'] == 1
    assert report['stored_measurements'] == 1
    fetch.assert_called_once_with('plasma')


def test_live_noop_does_not_refresh_receipt_and_revisions_must_be_ordered():
    session = AsyncMock()
    session.execute.return_value = Mock(rowcount=0)
    records = frame(('v', 450., NOW)).assign(source_product='backup').to_dict('records')
    written = asyncio.run(write_measurements(session, records, policy=WritePolicy.LIVE))
    assert written == 0
    session.execute.assert_awaited_once()
    compiled = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert 'quality IS DISTINCT FROM' in sql
    assert 'excluded.received_at >= measurement.received_at' in sql


def test_live_receipt_uses_actual_changed_record_time():
    session = AsyncMock()
    received = NOW - timedelta(seconds=20)
    session.execute.return_value = Mock(rowcount=1)
    records = frame(('v', 450., NOW - timedelta(minutes=1))).assign(
        source_product='primary', received_at=received).to_dict('records')
    asyncio.run(write_measurements(session, records, policy=WritePolicy.LIVE))
    assert session.execute.await_count == 1
    receipt = session.execute.call_args_list[0].args[0].compile(dialect=postgresql.dialect())
    assert receipt.params['received_at_m0'] == received


def storage(monkeypatch):
    session = AsyncMock()
    session.execute.return_value = Mock(scalar_one=Mock(return_value=True), rowcount=1)
    context = AsyncMock()
    context.__aenter__.return_value = session
    monkeypatch.setattr(live, 'get_db_session', Mock(return_value=context))
    return session


def test_locked_product_fetches_outside_transaction_without_writing(monkeypatch):
    session = storage(monkeypatch)
    session.execute.return_value = Mock(scalar_one=Mock(return_value=False))
    fetch = Mock(return_value=frame(('bz', -3., NOW)).assign(source_product='swpc.rtsw_mag'))
    monkeypatch.setitem(live.LIVE_LOADERS, 'swpc.rtsw_mag', fetch)
    result = asyncio.run(live.collect_numeric(load_observation_config(), ['bz'], now=NOW))
    assert result['downloaded_measurements'] == 1 and result['stored_measurements'] == 0
    fetch.assert_called_once()
    session.commit.assert_not_awaited()


def test_failed_primary_commit_allows_secondary_to_cover_same_proton_samples(monkeypatch):
    from sqlalchemy.exc import OperationalError

    metrics = ['proton_10mev', 'proton_100mev']
    session = storage(monkeypatch)
    session.commit.side_effect = [OperationalError(None, None, OSError('connection lost')), None]
    for product in ('goes.protons', 'goes.protons_secondary'):
        samples = frame((metrics[0], .5, NOW), (metrics[1], .1, NOW)).assign(source_product=product)
        monkeypatch.setitem(live.LIVE_LOADERS, product, Mock(return_value=samples))

    report = asyncio.run(live.collect_numeric(load_observation_config(), metrics, now=NOW))
    primary, secondary = report['source_attempts']
    assert 'connection lost' in primary['error']
    assert secondary['accepted_measurements'] == 2
    assert report['status'] == 'complete' and report['failed_metrics'] == []
    assert report['latest_observed_at'] == dict.fromkeys(metrics, NOW.isoformat())
    session.rollback.assert_awaited_once()


def test_collection_writes_full_feed_once_and_reports_only_usable_selected_values(monkeypatch):
    session = storage(monkeypatch)
    fetch = Mock(return_value=pd.DataFrame({'timestamp': [NOW], 'bx': [1.], 'by': [None], 'bz': [-4.], 'bt': [6.]}))
    monkeypatch.setattr(loaders.solar_wind, 'fetch_records', fetch)
    session.execute.return_value.rowcount = 3
    report = asyncio.run(live.collect_numeric(load_observation_config(), ['bz', 'by'], now=NOW))
    fetch.assert_called_once_with('mag')
    assert report['downloaded_measurements'] == 3
    assert report['selected_measurements'] == 1
    assert report['stored_measurements'] == 3
    assert report['failed_metrics'] == ['by']
    # Advisory lock and one measurement insert; no diagnostic writes.
    assert session.execute.await_count == 2
    insert = session.execute.call_args_list[1].args[0].compile(dialect=postgresql.dialect())
    assert [insert.params[f'metric_m{i}'] for i in range(3)] == ['bx', 'bz', 'bt']
    assert all(insert.params[f'quality_m{i}'] is None for i in range(3))
    assert insert.params['received_at_m2'] >= NOW
    session.commit.assert_awaited_once()


def test_storage_failure_rolls_back_records_and_reports_failure(monkeypatch, caplog):
    from psycopg.errors import DeadlockDetected
    from sqlalchemy.exc import OperationalError

    session = storage(monkeypatch)
    monkeypatch.setitem(live.LIVE_LOADERS, 'usgs.dst3_1m', Mock(side_effect=OSError('offline')))
    error = OperationalError('INSERT INTO measurement ...', {}, DeadlockDetected('deadlock detected'))
    session.execute.side_effect = [Mock(scalar_one=Mock(return_value=True)), error]
    monkeypatch.setattr(loaders.geomagnetic, 'fetch_records', Mock(return_value=pd.DataFrame({'timestamp': [NOW], 'dst': [-20.]})))
    report = asyncio.run(live.collect_numeric(load_observation_config(), ['dst'], now=NOW))
    assert report['failed_metrics'] == ['dst']
    assert report['downloaded_measurements'] == 1
    assert report['selected_measurements'] == report['stored_measurements'] == 0
    attempts = {attempt['product']: attempt for attempt in report['source_attempts']}
    assert attempts['swpc.dst']['error'] == 'Database write failed (40P01): deadlock detected'
    assert 'swpc.dst' in caplog.text and 'deadlock detected' in caplog.text
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


def test_rejected_provider_records_are_not_written(monkeypatch):
    monkeypatch.setitem(live.LIVE_LOADERS, 'swpc.kp_1m', Mock(side_effect=OSError('offline')))
    session = storage(monkeypatch)
    monkeypatch.setattr(loaders.geomagnetic, 'fetch_records', Mock(
        return_value=pd.DataFrame(columns=['timestamp', 'kp', 'ap'])))
    report = asyncio.run(live.collect_numeric(load_observation_config(), ['kp'], now=NOW))
    assert report['downloaded_measurements'] == 0
    assert report['failed_metrics'] == ['kp']
    session.execute.assert_not_awaited()


def test_f107_uses_common_persistence_and_keeps_last_duplicate(monkeypatch):
    session = storage(monkeypatch)
    monkeypatch.setattr(loaders.f107, 'fetch_f107', Mock(return_value=pd.DataFrame({
        'timestamp': [NOW, NOW, NOW + timedelta(days=1)], 'f10_7': [150., 160., 999.]})))
    config = load_observation_config().model_copy(deep=True)
    config.observations['f10_7'].sources.live = ['swpc.f107']
    report = asyncio.run(live.collect_numeric(config, ['f10_7'], now=NOW))
    assert report['failed_metrics'] == []
    assert report['downloaded_measurements'] == 1
    session.execute.assert_awaited_once()
    insert = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert insert.params['value_m0'] == 160.
    assert insert.params['source_product_m0'] == 'swpc.f107'
    assert insert.params['quality_m0'] is None
    session.commit.assert_awaited_once()
