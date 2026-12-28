from contextlib import asynccontextmanager
from logging import INFO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call
from uuid import uuid4

import pytest
from prophet.config import ProphetConfig
from prophet.db.locks import GenerationBusy
from prophet.execution import ShutdownRequested
from prophet.schemas.forecast_status import ForecastPublication
from prophet.services.generation import cycle
from prophet.services.generation.calculation import CalculationRequest
from prophet.services.generation.products import PRODUCTS

pytestmark = pytest.mark.anyio


@pytest.fixture
def setup(monkeypatch):
    """Replace storage, input reads and model processes around the public cycle."""
    from common import config

    published = ForecastPublication(status='published', release_id=uuid4())
    recorders = {name: Mock(run_id=name, product=name, snapshot=AsyncMock(), store=AsyncMock(),
                            finish=AsyncMock(return_value=published)) for name in PRODUCTS}
    runtime = SimpleNamespace(workdir='.', models_registry={'models': {}})
    state = SimpleNamespace(
        recorders=recorders, runtime=runtime, writers=[], held=0,
        inputs=SimpleNamespace(observations=SimpleNamespace(points=[])),
        begin=AsyncMock(side_effect=lambda product, *args, **kwargs: recorders[product]),
        calculate=Mock(return_value=[]), before_dispatch=Mock(),
    )
    state.read = AsyncMock(return_value=state.inputs)
    state.execute = Mock(side_effect=lambda target, *args, **kwargs: target(*args))

    @asynccontextmanager
    async def generation_lock():
        assert state.held == 0
        state.held += 1
        writer = object()
        state.writers.append(writer)
        try:
            yield writer
        finally:
            state.held -= 1

    monkeypatch.setattr(config, 'get_config', lambda: runtime)
    monkeypatch.setattr(cycle, 'load_config', lambda: ProphetConfig(calculation_timeout_seconds=17))
    monkeypatch.setattr(cycle, 'provenance', lambda _: {'source': 'test'})
    monkeypatch.setattr(cycle, 'generation_lock', generation_lock)
    monkeypatch.setattr(cycle, 'RunRecorder', SimpleNamespace(begin=state.begin))
    monkeypatch.setattr(cycle, 'load_product_inputs', state.read)
    monkeypatch.setattr(cycle, 'calculate_serialized', state.calculate)
    monkeypatch.setattr(cycle, 'execute', state.execute)
    monkeypatch.setattr(cycle, 'before_dispatch', state.before_dispatch)
    monkeypatch.delenv('ARGUS_SCHEDULED_JOB', raising=False)
    return state


async def test_full_cycle_shares_cutoff_and_cache_and_publishes_each_product_before_next(setup):
    seen = []

    def compute(request):
        setup.recorders[request.product].snapshot.assert_called_once_with(setup.inputs)
        if seen:
            setup.recorders[seen[-1]].finish.assert_called_once_with()
        seen.append(request.product)
        return []

    setup.calculate.side_effect = compute
    await cycle.generate('all')
    assert seen == list(PRODUCTS)
    assert [item.args[0] for item in setup.begin.await_args_list] == list(PRODUCTS)
    assert [item.args[0] for item in setup.read.await_args_list] == list(PRODUCTS)
    assert len({item.args[1] for item in setup.read.await_args_list}) == 1
    assert len({id(item.args[2]) for item in setup.read.await_args_list}) == 1
    for recorder in setup.recorders.values():
        recorder.finish.assert_called_once_with()


async def test_each_product_takes_its_own_writer_lock(setup):
    await cycle.generate('regular')
    assert len(set(map(id, setup.writers))) == len(PRODUCTS) - 1
    assert [item.kwargs['writer'] for item in setup.begin.await_args_list] == setup.writers
    assert setup.held == 0


@pytest.mark.parametrize('failed_product', ['geomagnetic-activity', 'atmospheric-density'])
async def test_model_failure_does_not_block_other_products(setup, failed_product):
    failure = ValueError('model failed')

    def compute(request):
        if request.product == failed_product:
            raise failure
        return []

    setup.calculate.side_effect = compute
    with pytest.raises(cycle.GenerationFailed, match=f'{failed_product}: model failed') as error:
        await cycle.generate('all')
    assert error.value.failures == {failed_product: failure}
    assert setup.calculate.call_count == len(PRODUCTS)
    for name, recorder in setup.recorders.items():
        if name == failed_product:
            recorder.finish.assert_called_once_with(error=failure)
        else:
            recorder.finish.assert_called_once_with()


async def test_publication_failure_is_recorded_and_other_products_continue(setup):
    failure = ValueError('checksum mismatch')
    setup.recorders['dst'].finish.side_effect = [failure, None]
    with pytest.raises(cycle.GenerationFailed):
        await cycle.generate('all')
    assert setup.recorders['dst'].finish.call_args_list == [call(), call(error=failure)]
    assert setup.calculate.call_count == len(PRODUCTS)


async def test_snapshot_failure_prevents_that_product_calculation(setup):
    failure = RuntimeError('database unavailable')
    setup.recorders['dst'].snapshot.side_effect = failure
    with pytest.raises(cycle.GenerationFailed):
        await cycle.generate('dst')
    setup.recorders['dst'].finish.assert_called_once_with(error=failure)
    setup.calculate.assert_not_called()


async def test_input_failure_is_recorded_and_other_products_continue(setup):
    failure = RuntimeError('hourly input unavailable')

    async def read(product, *args, **kwargs):
        if product == 'dst':
            raise failure
        return setup.inputs

    setup.read.side_effect = read
    with pytest.raises(cycle.GenerationFailed) as error:
        await cycle.generate('regular')
    assert error.value.failures == {'dst': failure}
    setup.recorders['dst'].snapshot.assert_not_called()
    setup.recorders['dst'].finish.assert_awaited_once_with(error=failure)
    setup.recorders['hmf'].finish.assert_awaited_once_with()


@pytest.mark.parametrize('failure', [GenerationBusy('busy'), RuntimeError('lock lost')])
async def test_writer_failure_skips_only_that_product(setup, failure):
    first, *others = PRODUCTS

    async def begin(product, *args, **kwargs):
        if product == first:
            raise failure
        return setup.recorders[product]

    setup.begin.side_effect = begin
    with pytest.raises(cycle.GenerationFailed) as error:
        await cycle.generate('all')
    assert error.value.failures == {first: failure}
    assert [item.args[0].product for item in setup.calculate.call_args_list] == others


async def test_shutdown_records_interruption_and_stops_dispatch(setup):
    interruption = ShutdownRequested('stopping')
    setup.read.side_effect = interruption
    with pytest.raises(ShutdownRequested):
        await cycle.generate('all')
    assert setup.begin.call_count == 1
    setup.recorders[next(iter(PRODUCTS))].finish.assert_called_once_with(error=interruption)
    setup.calculate.assert_not_called()


async def test_shutdown_after_loading_inputs_does_not_record_snapshot_or_calculate(setup):
    interruption = ShutdownRequested('stopped after inputs')
    setup.before_dispatch.side_effect = [None, interruption]
    with pytest.raises(ShutdownRequested):
        await cycle.generate('dst')
    setup.read.assert_called_once()
    setup.recorders['dst'].snapshot.assert_not_called()
    setup.recorders['dst'].finish.assert_called_once_with(error=interruption)
    setup.calculate.assert_not_called()


async def test_invalid_selection_has_no_side_effects(setup):
    with pytest.raises(ValueError):
        await cycle.generate('unsupported')
    setup.begin.assert_not_called()
    setup.read.assert_not_called()


async def test_every_cycle_reads_new_inputs(setup):
    await cycle.generate('dst')
    await cycle.generate('dst')
    first, second = setup.read.await_args_list
    assert first.args[2] is not second.args[2]


@pytest.mark.parametrize('scheduled_job,trigger', [(None, 'manual'), ('generation:regular', 'scheduled')])
async def test_run_records_trigger_and_provenance(setup, monkeypatch, scheduled_job, trigger):
    if scheduled_job:
        monkeypatch.setenv('ARGUS_SCHEDULED_JOB', scheduled_job)
    await cycle.generate('dst')
    assert setup.begin.call_args.args == ('dst', trigger, setup.runtime)
    assert setup.begin.call_args.kwargs['details'] == {'source': 'test'}


async def test_calculation_uses_configured_timeout_and_only_serializable_request(setup):
    await cycle.generate('dst')
    setup.execute.assert_called_once()
    target, request = setup.execute.call_args.args
    assert target is setup.calculate
    assert isinstance(request, CalculationRequest)
    assert request.inputs is setup.inputs
    assert setup.execute.call_args.kwargs == {'timeout_seconds': 17}


async def test_kept_release_is_logged_without_claiming_publication(setup, caplog):
    setup.recorders['dst'].finish.return_value = ForecastPublication(status='kept_current', reason='newer_issue_time')
    caplog.set_level(INFO)
    await cycle.generate('dst')
    assert 'kept the current release (dst): newer_issue_time' in caplog.text


async def test_timed_out_optional_input_uses_fallback(monkeypatch):
    from datetime import UTC, datetime

    from forecast.inputs import CoronalTrack, ForecastInputs
    from forecast.observation import Observation
    from prophet.services.inputs import loader

    now = datetime.now(UTC)
    inputs = ForecastInputs(as_of=now, read_at=now, observations=Observation(points=[]))
    track = CoronalTrack(observed_at=now, sha256='0' * 64, values=[])
    execute = Mock(side_effect=[inputs, TimeoutError('input preparation exceeded budget'), track, []])
    monkeypatch.setattr(loader, 'execute', execute)
    result = await loader.load_product_inputs('solar-wind-speed', now, {}, timeout_seconds=540)
    assert result.solar_wind_events is None
    assert result.coronal_track == track
    assert execute.call_args_list == [
        call(loader.read_source, source, now, timeout_seconds=540) for source in ('hourly', 'events', 'coronal_track', 'proswin_cache')
    ]
