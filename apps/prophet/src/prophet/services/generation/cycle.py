"""One-shot product generation and publication."""
import asyncio
import logging
import os
from datetime import UTC, datetime

from prophet.config import load_config
from prophet.db.locks import generation_lock
from prophet.execution import before_dispatch, execute
from prophet.services.generation.calculation import (
    CalculationRequest,
    calculate_serialized,
)
from prophet.services.generation.products import select_products
from prophet.services.inputs.loader import load_product_inputs
from prophet.services.releases.recording import RunRecorder, provenance

logger = logging.getLogger(__name__)


class GenerationFailed(RuntimeError):
    def __init__(self, failures: dict[str, Exception]):
        self.failures = failures
        super().__init__('Forecast generation failed: ' + '; '.join(
            f'{product}: {error}' for product, error in failures.items()))


async def generate(selection: str) -> None:
    """Publish each selected product independently from one input cutoff."""
    from common.config import get_config

    products = select_products(selection)
    runtime = get_config()
    timeout_seconds = load_config().calculation_timeout_seconds
    details = provenance(runtime)
    trigger = 'scheduled' if os.getenv('ARGUS_SCHEDULED_JOB') else 'manual'
    as_of = datetime.now(UTC)
    sources = {}
    failures = {}
    for product in products:
        before_dispatch()
        try:
            # Release the lock between products to let the fast L1 forecasts publish.
            async with generation_lock() as writer:
                run = await RunRecorder.begin(product, trigger, runtime, writer=writer, details=details)
                logger.info('Prophet run %s started (%s)', run.run_id, product)
                await _run_product(run, runtime, as_of, sources, timeout_seconds)
        except Exception as exc:  # noqa: BLE001 - products fail independently.
            logger.warning('Prophet generation failed (%s): %s', product, exc)
            failures[product] = exc
    if failures:
        raise GenerationFailed(failures)


async def _run_product(run: RunRecorder, runtime, as_of: datetime, sources: dict, timeout_seconds: float) -> None:
    try:
        inputs = await load_product_inputs(run.product, as_of, sources, timeout_seconds=timeout_seconds)
        before_dispatch()
        await run.snapshot(inputs)
        request = CalculationRequest(run.product, inputs, runtime.workdir, runtime.models_registry['models'])
        artifacts = await asyncio.to_thread(execute, calculate_serialized, request, timeout_seconds=timeout_seconds)
        for artifact in artifacts:
            await run.store(artifact.name, artifact.content, artifact.model_info,
                            artifact.row_count, artifact.columns)
        publication = await run.finish()
    except BaseException as exc:
        await run.finish(error=exc)
        raise
    if publication.status == 'published':
        logger.info('Prophet run %s published %s (%s)', run.run_id, publication.release_id, run.product)
    else:
        logger.info('Prophet run %s kept the current release (%s): %s', run.run_id, run.product, publication.reason)
