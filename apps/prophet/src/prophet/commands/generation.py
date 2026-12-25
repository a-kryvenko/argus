"""One-shot forecast generation with supervised calculation processes."""
import logging

logger = logging.getLogger(__name__)


async def run(args):
    from prophet.execution import ShutdownRequested, supervise
    from prophet.services.generation.cycle import generate

    try:
        with supervise():
            await generate(args.product)
    except ShutdownRequested:
        logger.info('Prophet generation stopped')
        raise SystemExit(130)
