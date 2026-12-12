import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from clio.config import load_observation_config
from clio.ingestion import collect_numeric as live
from clio.ingestion.utils.measurements import WritePolicy, write_measurements
from clio.ingestion.utils.products import PRODUCTS
from clio.providers import f107, geomagnetic, solar_wind
from sqlalchemy.dialects import postgresql

from apps.clio.tests.numeric_support import fetch_and_select

NOW = datetime(2026, 9, 28, 12, 0, tzinfo=UTC)


def frame(*rows):
    return pd.DataFrame(rows, columns=['metric', 'value', 'observed_at']).assign(received_at=NOW)


def policies(**sources):
    return {metric: SimpleNamespace(live_resolution_minutes=load_observation_config().observations[metric].live_resolution_minutes, sources=SimpleNamespace(live=names),
                                    freshness_minutes=load_observation_config().observations[metric].freshness_minutes) for metric, names in sources.items()}


def test_products_are_fetched_separately_even_with_the_same_callable():
    wind = AsyncMock(return_value=frame(('bx', -3., NOW), ('v', 450., NOW)))
    result, report = asyncio.run(fetch_and_select(['bx', 'v'], policies(bx=['mag'], v=['plasma']),
                                                {'mag': wind, 'plasma': wind}, NOW))
    assert wind.await_count == 2
    assert result.source_product.tolist() == ['mag', 'plasma']
    assert [failure.target for failure in report.failures] == []


def test_fallback_fills_missing_slots_without_replacing_primary_values():
    primary = AsyncMock(return_value=frame(('v', 400., NOW - timedelta(hours=1)),
                                               ('n', 5., NOW)))
    fallback = AsyncMock(return_value=frame(('v', 450., NOW), ('n', 99., NOW)))
    result, report = asyncio.run(fetch_and_select(['v', 'n'], policies(v=['p', 'f'], n=['p', 'f']),
                                                {'p': primary, 'f': fallback}, NOW))
    assert result[result.metric == 'n'].value.tolist() == [5.]
    assert result[result.metric == 'v'].value.tolist() == [400., 450.]
    assert [failure.target for failure in report.failures] == []


def test_standby_protons_are_requested_only_for_stale_bands():
    metrics = ['proton_10mev', 'proton_100mev']
    primary = AsyncMock(return_value=frame(
        (metrics[0], .5, NOW - timedelta(minutes=15)), (metrics[1], .1, NOW - timedelta(minutes=20))))
    standby = AsyncMock(return_value=frame((metrics[0], 1., NOW), (metrics[1], .2, NOW)))
    sources = {'goes.protons': primary, 'goes.protons_secondary': standby}
    config = load_observation_config()
    _, report = asyncio.run(fetch_and_select(metrics, config.observations, sources, NOW))
    assert report.attempts[1].metrics == (metrics[1],)
    assert report.status == 'complete'
    standby.assert_awaited_once()

    standby.reset_mock()
    primary.return_value = frame((metrics[0], .5, NOW), (metrics[1], .1, NOW))
    _, report = asyncio.run(fetch_and_select(metrics, config.observations, sources, NOW))
    assert report.status == 'complete'
    standby.assert_not_awaited()


def test_failed_products_do_not_prevent_other_sources_from_succeeding():
    failed = AsyncMock(side_effect=OSError('offline'))
    good = AsyncMock(return_value=frame(('dst', -70., NOW)))
    result, report = asyncio.run(fetch_and_select(['bx', 'v', 'dst'], policies(bx=['mag'], v=['plasma'], dst=['dst']),
                                                {'mag': failed, 'plasma': failed, 'dst': good}, NOW))
    assert failed.await_count == 2
    assert result.value.tolist() == [-70.]
    assert {failure.target for failure in report.failures} == {'bx', 'v'}
    assert [a.error for a in report.attempts if a.error] == ['offline', 'offline']


def test_freshness_quality_and_future_times_are_checked_per_metric():
    source = AsyncMock(return_value=frame(
        ('v', 400., NOW - timedelta(hours=1)), ('v', 500., NOW + timedelta(minutes=1)),
        ('n', -1e31, NOW), ('kp', 10., NOW), ('dst', -80., NOW - timedelta(hours=2)),
        ('f10_7', 150., NOW - timedelta(days=1))))
    metrics = ['v', 'n', 'kp', 'dst', 'f10_7']
    result, report = asyncio.run(fetch_and_select(metrics, policies(**{m: ['source'] for m in metrics}),
                                                {'source': source}, NOW))
    assert {failure.target for failure in report.failures} == {'v', 'n', 'kp'}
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
        _, report = await fetch_and_select(['v', 'dst'], policies(v=['v'], dst=['dst']), sources, NOW)
        assert [failure.target for failure in report.failures] == []

    asyncio.run(scenario())


def test_geomagnetic_loader_returns_native_values_without_storage(monkeypatch):
    fetch = Mock(return_value=frame(('kp', 3.33, NOW), ('ap', 18., NOW)))
    monkeypatch.setattr(geomagnetic, 'fetch_records', fetch)
    result = geomagnetic.fetch_kp(NOW - timedelta(days=1), NOW + timedelta(microseconds=1))
    fetch.assert_called_once_with('kp')
    assert result.value.tolist() == [3.33, 18.]
    assert result.received_at.min() >= NOW


def test_native_error_propagates(monkeypatch):
    monkeypatch.setattr(geomagnetic, 'fetch_records', Mock(side_effect=OSError('offline')))
    with pytest.raises(OSError):
        geomagnetic.fetch_dst(NOW - timedelta(days=1), NOW)


def test_live_saves_partial_results_without_normalization(monkeypatch):
    config = load_observation_config()
    storage(monkeypatch)
    fetch = Mock(return_value=frame(('v', 450., NOW)))
    monkeypatch.setattr(solar_wind, 'fetch_records', fetch)
    report = asyncio.run(live.collect_numeric(config, ['v', 'n'], now=NOW))
    assert [failure.target for failure in report.failures] == ['n']
    assert report.details['downloaded_measurements'] == 1
    assert report.details['stored_measurements'] == 1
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


def set_live_loader(monkeypatch, name, loader):
    monkeypatch.setitem(PRODUCTS, name, replace(PRODUCTS[name], live=loader))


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
    set_live_loader(monkeypatch, 'swpc.rtsw_mag', fetch)
    result = asyncio.run(live.collect_numeric(load_observation_config(), ['bz'], now=NOW))
    assert result.details['downloaded_measurements'] == 1 and result.details['stored_measurements'] == 0
    assert result.status == 'busy'
    assert result.details['busy_products'] == ['swpc.rtsw_mag']
    fetch.assert_called_once()
    session.commit.assert_not_awaited()


def test_failed_primary_commit_allows_secondary_to_cover_same_proton_samples(monkeypatch):
    from sqlalchemy.exc import OperationalError

    metrics = ['proton_10mev', 'proton_100mev']
    session = storage(monkeypatch)
    session.commit.side_effect = [OperationalError(None, None, OSError('connection lost')), None]
    for product in ('goes.protons', 'goes.protons_secondary'):
        samples = frame((metrics[0], .5, NOW), (metrics[1], .1, NOW)).assign(source_product=product)
        set_live_loader(monkeypatch, product, Mock(return_value=samples))

    report = asyncio.run(live.collect_numeric(load_observation_config(), metrics, now=NOW))
    primary, secondary = report.attempts
    assert 'connection lost' in primary.error
    assert secondary.details['accepted_measurements'] == 2
    assert report.status == 'complete' and [failure.target for failure in report.failures] == []
    assert report.details['latest_observed_at'] == dict.fromkeys(metrics, NOW.isoformat())
    session.rollback.assert_awaited_once()


def test_collection_stores_only_selected_metrics_and_explicit_rejections(monkeypatch):
    session = storage(monkeypatch)
    samples = frame(('bx', 1., NOW), ('by', None, NOW), ('bz', -4., NOW), ('bt', 6., NOW))
    samples['quality'] = [None, 'missing', None, None]
    fetch = Mock(return_value=samples)
    monkeypatch.setattr(solar_wind, 'fetch_records', fetch)
    session.execute.return_value.rowcount = 2
    report = asyncio.run(live.collect_numeric(load_observation_config(), ['bz', 'by'], now=NOW))
    fetch.assert_called_once_with('mag')
    assert report.details['downloaded_measurements'] == 4
    assert report.details['selected_measurements'] == report.details['stored_measurements'] == 2
    assert [failure.target for failure in report.failures] == ['by']
    assert session.execute.await_count == 2
    insert = session.execute.call_args_list[1].args[0].compile(dialect=postgresql.dialect())
    assert [insert.params[f'metric_m{i}'] for i in range(2)] == ['bz', 'by']
    assert insert.params['quality_m1'] == 'missing'
    assert insert.params['received_at_m0'] >= NOW
    session.commit.assert_awaited_once()


def test_storage_failure_rolls_back_records_and_reports_failure(monkeypatch, caplog):
    from psycopg.errors import DeadlockDetected
    from sqlalchemy.exc import OperationalError

    session = storage(monkeypatch)
    set_live_loader(monkeypatch, 'usgs.dst3_1m', Mock(side_effect=OSError('offline')))
    error = OperationalError('INSERT INTO measurement ...', {}, DeadlockDetected('deadlock detected'))
    session.execute.side_effect = [Mock(scalar_one=Mock(return_value=True)), error]
    monkeypatch.setattr(geomagnetic, 'fetch_records', Mock(return_value=frame(('dst', -20., NOW))))
    report = asyncio.run(live.collect_numeric(load_observation_config(), ['dst'], now=NOW))
    assert [failure.target for failure in report.failures] == ['dst']
    assert report.details['downloaded_measurements'] == 1
    assert report.details['selected_measurements'] == report.details['stored_measurements'] == 0
    attempts = {attempt.product: attempt for attempt in report.attempts}
    assert attempts['swpc.dst'].error == 'Database write failed (40P01): deadlock detected'
    assert 'swpc.dst' in caplog.text and 'deadlock detected' in caplog.text
    session.rollback.assert_awaited_once()
    session.commit.assert_not_awaited()


def test_rejected_provider_records_are_not_written(monkeypatch):
    set_live_loader(monkeypatch, 'swpc.kp_1m', Mock(side_effect=OSError('offline')))
    session = storage(monkeypatch)
    monkeypatch.setattr(geomagnetic, 'fetch_records', Mock(
        return_value=frame()))
    report = asyncio.run(live.collect_numeric(load_observation_config(), ['kp'], now=NOW))
    assert report.details['downloaded_measurements'] == 0
    assert [failure.target for failure in report.failures] == ['kp']
    session.execute.assert_not_awaited()


def test_f107_uses_common_persistence_under_its_product_lock(monkeypatch):
    session = storage(monkeypatch)
    monkeypatch.setattr(f107, 'fetch_f107', Mock(return_value=frame(('f10_7', 160., NOW))))
    config = load_observation_config().model_copy(deep=True)
    config.observations['f10_7'].sources.live = ['swpc.f107']
    report = asyncio.run(live.collect_numeric(config, ['f10_7'], now=NOW))
    assert [failure.target for failure in report.failures] == []
    assert report.details['downloaded_measurements'] == 1
    lock, write = session.execute.await_args_list
    assert 'pg_try_advisory_xact_lock' in str(lock.args[0])
    insert = write.args[0].compile(dialect=postgresql.dialect())
    assert insert.params['value_m0'] == 160.
    assert insert.params['source_product_m0'] == 'swpc.f107'
    assert insert.params['quality_m0'] is None
    session.commit.assert_awaited_once()
