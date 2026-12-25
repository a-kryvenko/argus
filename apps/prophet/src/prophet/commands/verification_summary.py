"""Prepare the rolling verification documents served by Prophet API."""
import asyncio
import logging
from time import monotonic

logger = logging.getLogger(__name__)


async def run(args):
    from common.config import get_config

    from prophet.config import load_config
    from prophet.execution import ShutdownRequested, supervise
    from prophet.services.heavy_task import wait_for_heavy_task
    from prophet.services.verification_summary import publish_verification_summary

    timeout = load_config().verification_timeout_seconds
    try:
        with supervise():
            deadline = monotonic() + timeout
            async with asyncio.timeout(timeout), wait_for_heavy_task(get_config().data_root):
                count = await publish_verification_summary(deadline=deadline)
    except ShutdownRequested:
        raise SystemExit(130)
    logger.info('Prepared rolling verification for %d forecast products', count)
