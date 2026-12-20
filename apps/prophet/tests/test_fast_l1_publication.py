import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call
from uuid import uuid4

import httpx
import pandas as pd
import pytest
import yaml
from forecast.predictions import FAST_BT_ARTIFACT, FAST_BT_COLUMNS, FAST_L1_ARTIFACT
from prophet.schemas.forecast_release import (
    FAST_BT_PRODUCT,
    FAST_L1_PRODUCT,
    ForecastArtifact,
    ForecastRelease,
)
from prophet.services.generation import fast_l1
from prophet.services.inputs.l1_geomagnetic import WIND_PRODUCTS


def test_fast_l1_publishes_a_joint_exact_time_release_at_most_once(monkeypatch):
    issue = datetime(2026, 1, 2, 1, 5, 20, tzinfo=UTC)
    valid = pd.Timestamp(issue).ceil('3h')
    trigger = issue - timedelta(minutes=5)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return issue.astimezone(tz)

    monkeypatch.setattr(fast_l1, 'datetime', Clock)
    frame = pd.DataFrame({'valid_time': [valid], 'p_kp_ge_4': [.7], 'p_kp_ge_5': [.4], 'p_kp_ge_6': [.2],
                          'ap_q10': [9], 'ap_q50': [32], 'ap_q90': [80]})
    source = fast_l1.PendingUpdate(FAST_L1_PRODUCT, issue, trigger, frame, {'as_of': issue.isoformat()},
                                   {'model': 'fast'})
    writer = object()

    @asynccontextmanager
    async def lock(_):
        yield writer

    recorder = SimpleNamespace(snapshot_payload=AsyncMock(), store=AsyncMock(),
                               finish=AsyncMock(return_value=SimpleNamespace(status='published', release_id=uuid4())))
    begin = AsyncMock(return_value=recorder)
    monkeypatch.setattr(fast_l1, 'writer_lock', lock)
    monkeypatch.setattr(fast_l1, 'published_wind_cutoff', AsyncMock(side_effect=[None, trigger]))
    monkeypatch.setattr(fast_l1.RunRecorder, 'begin', begin)

    async def check():
        runtime = object()
        await fast_l1.FastL1Update().publish(runtime, source)
        await fast_l1.FastL1Update().publish(runtime, source)
        begin.assert_awaited_once_with(FAST_L1_PRODUCT, 'scheduled', runtime, writer=writer)
        name, content, model_info, rows, columns = recorder.store.await_args.args
        assert name == FAST_L1_ARTIFACT
        artifact = ForecastArtifact(name=name, sha256=sha256(content).hexdigest(), row_count=rows,
                                    columns=columns, csv_text=content.decode(), model_info=model_info)
        release = ForecastRelease(release_id=uuid4(), run_id=uuid4(), product=FAST_L1_PRODUCT,
                                  published_at=issue, issue_time=issue, artifacts=[artifact])
        assert release.issue_time == issue
        assert 'lead_hours' not in columns
        recorder.finish.assert_awaited_once_with()

    asyncio.run(check())


def test_fast_l1_release_rejects_wrong_clock_or_unordered_distribution():
    issue = datetime(2026, 1, 2, 1, 5, tzinfo=UTC)
    columns = ['issue_time', 'valid_time', 'p_kp_ge_4', 'p_kp_ge_5', 'p_kp_ge_6',
               'ap_q10', 'ap_q50', 'ap_q90']
    for end, p5 in ((datetime(2026, 1, 2, 4, tzinfo=UTC), '.4'),
                    (datetime(2026, 1, 2, 3, tzinfo=UTC), '.9')):
        content = f"{','.join(columns)}\n{issue.isoformat()},{end.isoformat()},.7,{p5},.2,9,32,80\n"
        with pytest.raises(ValueError, match='Invalid fast L1'):
            ForecastArtifact(name=FAST_L1_ARTIFACT, sha256=sha256(content.encode()).hexdigest(), row_count=1,
                             columns=columns, csv_text=content, model_info={})


def test_fast_l1_retries_the_original_issue_when_the_writer_is_busy(monkeypatch):
    runtime = SimpleNamespace(models_registry={'models': {'geomagnetic_fast_l1': {}}})
    monkeypatch.setattr(fast_l1, 'get_config', lambda: runtime)
    runner = fast_l1.FastL1Update()
    update = object()
    runner._calculate_from_clio = Mock(return_value=[update])
    runner.publish = AsyncMock(side_effect=[fast_l1.GenerationBusy(), None])

    async def check():
        await runner.poll()
        assert runner.pending == [update]
        await runner.poll()
        assert runner.pending == []
        runner._calculate_from_clio.assert_called_once_with(runtime)
        assert runner.publish.await_args_list == [call(runtime, update), call(runtime, update)]

    asyncio.run(check())


def test_fast_l1_poll_calculates_all_products_from_clio(monkeypatch):
    issue = datetime(2026, 1, 2, 1, 5, 20, tzinfo=UTC)
    clock_end = issue.replace(second=0)
    front = clock_end - timedelta(minutes=15)
    wind = {metric: {'time_basis': 'measurement', 'aggregation': 'source', 'resolution_seconds': 60, 'points': []}
            for metric in WIND_PRODUCTS}
    quiet = {'v': 400, 'n': 5, 'bx': 1, 'by': 3, 'bz': -3, 'bt': 5}
    disturbed = {'v': 720, 'n': 18, 'bx': 3, 'by': 4, 'bz': -16, 'bt': 18}
    for offset in range(240, 0, -1):
        observed_at = clock_end - timedelta(minutes=offset)
        values = quiet if observed_at < front else disturbed
        for metric, product in WIND_PRODUCTS.items():
            wind[metric]['points'].append({
                'observed_at': observed_at.isoformat(), 'received_at': (observed_at + timedelta(minutes=1)).isoformat(),
                'source_product': product, 'spacecraft': 'DSCOVR', 'value': values[metric],
            })

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return issue.astimezone(tz)

    requests = []

    def serve(request: httpx.Request) -> httpx.Response:
        assert request.headers['Authorization'] == 'Bearer test-token'
        requests.append(request.url.path)
        if request.url.path == '/internal/v1/observations/operational':
            assert request.url.params['metrics'] == ','.join(WIND_PRODUCTS)
            assert request.url.params['max_age_minutes'] == '241'
            return httpx.Response(200, json={'success': True, 'data': wind})
        assert request.url.path == '/internal/v1/observations/history'
        assert request.url.params['metrics'] == 'kp,dst'
        rows = [{'time': '2026-01-01T21:00:00Z', 'kp': 2.67, 'dst': -30},
                {'time': '2026-01-01T22:00:00Z', 'kp': 2.67, 'dst': -40}]
        return httpx.Response(200, json={'success': True, 'data': {'interval': '1h', 'points': rows}})

    root = Path(__file__).resolve().parents[3]
    runtime = SimpleNamespace(workdir=root, models_registry=yaml.safe_load((root / 'configs/models_registry.yaml').read_text()))
    client = httpx.Client
    monkeypatch.setattr(fast_l1.httpx, 'Client', lambda **kwargs: client(transport=httpx.MockTransport(serve), **kwargs))
    monkeypatch.setattr(fast_l1, 'datetime', Clock)
    monkeypatch.setattr(fast_l1, 'get_config', lambda: runtime)
    monkeypatch.setenv('OBSERVATIONS_URL', 'http://clio')
    monkeypatch.setenv('OBSERVATIONS_SERVICE_TOKEN', 'test-token')
    runner = fast_l1.FastL1Update()
    runner.publish = AsyncMock()

    asyncio.run(runner.poll())

    assert requests == ['/internal/v1/observations/operational', '/internal/v1/observations/history']
    updates = {published.args[1].product: published.args[1] for published in runner.publish.await_args_list}
    assert set(updates) == {FAST_L1_PRODUCT, FAST_BT_PRODUCT, fast_l1.FAST_SPEED_PRODUCT}
    assert all(update.issue_time == issue and not update.frame.empty for update in updates.values())
    assert updates[FAST_L1_PRODUCT].inputs['kp'][0]['kp'] == 2.67
    assert updates[fast_l1.FAST_SPEED_PRODUCT].frame.v_point.eq(720.).all()


def test_bt_fast_l1_release_accepts_multiple_hourly_targets():
    issue = datetime(2026, 1, 2, 1, 5, tzinfo=UTC)
    columns = ['issue_time', 'valid_time', *FAST_BT_COLUMNS]
    first, last = (issue.replace(minute=0) + timedelta(hours=hours) for hours in (1, 5))
    rows = [f'{issue.isoformat()},{time.isoformat()},.9,.6,.35' for time in (first, last)]
    content = '\n'.join([','.join(columns), *rows, ''])
    artifact = ForecastArtifact(name=FAST_BT_ARTIFACT, sha256=sha256(content.encode()).hexdigest(),
                                row_count=2, columns=columns, csv_text=content, model_info={})
    release = ForecastRelease(release_id=uuid4(), run_id=uuid4(), product=FAST_BT_PRODUCT,
                              published_at=issue, issue_time=issue, artifacts=[artifact])
    assert release.artifacts[0].row_count == 2
    late = content.replace(last.isoformat(), (last + timedelta(hours=1)).isoformat())
    with pytest.raises(ValueError, match='Invalid fast L1 target interval'):
        ForecastArtifact(name=FAST_BT_ARTIFACT, sha256=sha256(late.encode()).hexdigest(),
                         row_count=2, columns=columns, csv_text=late, model_info={})


def test_bt_fast_calculates_from_shared_wind_even_if_geomagnetic_history_is_unavailable(monkeypatch, tmp_path):
    issue = datetime(2026, 1, 2, 1, 5, tzinfo=UTC)
    trigger = SimpleNamespace(trigger_time=issue - timedelta(minutes=5), estimated_arrival=issue + timedelta(minutes=20))
    frame = pd.DataFrame({'valid_time': [pd.Timestamp(issue).ceil('h')], 'p_bt_ge_5': [.9],
                          'p_bt_ge_10': [.6], 'p_bt_ge_15': [.35]})
    wind = pd.DataFrame({'bt': [12]})
    index_history = Mock(side_effect=RuntimeError('indices unavailable'))
    bt = SimpleNamespace(forecast_frame=Mock(return_value=frame))
    detect = Mock(return_value=trigger)
    monkeypatch.setattr(fast_l1, 'find_trigger', detect)
    monkeypatch.setattr(fast_l1, 'load_model', lambda model, **_: (
        bt if model is fast_l1.FastL1BtForecaster else object(), {'model': model.registry_name},
    ))
    runtime = SimpleNamespace(workdir=tmp_path, models_registry={
        'models': {'geomagnetic_fast_l1': {}, 'hmf_fast_l1_bt': {}},
    })
    updates = fast_l1.FastL1Update().calculate(runtime, issue, wind, index_history)
    assert [item.product for item in updates] == [FAST_BT_PRODUCT]
    assert updates[0].frame is frame
    detect.assert_called_once()
    index_history.assert_called_once()
