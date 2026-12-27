"""Watch for space weather events and send notifications about them."""
import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path

import sentry_sdk
from apscheduler.triggers.interval import IntervalTrigger
from common.config import load_project_config
from common.db.session import dispose_engine
from common.scheduler import WorkerScheduler

from dashboard.services.notifications.delivery import deliver
from dashboard.services.notifications.detection import detect
from dashboard.services.upstream import upstream_client

logger = logging.getLogger(__name__)
DETECTION_SECONDS = 60
# A test message should arrive while the user is still looking at the page.
DELIVERY_SECONDS = 5


async def attempt(name: str, job: Callable[[], Awaitable[None]]):
    try:
        await job()
    except Exception as exc:
        logger.exception('Notification %s failed; the next run retries', name)
        sentry_sdk.capture_exception(exc)


async def _worker(heartbeat_file: Path | None):
    load_project_config()
    scheduler = WorkerScheduler()
    try:
        async with upstream_client(max_connections=8) as client:
            for name, seconds, job in (('detection', DETECTION_SECONDS, lambda: detect(client)),
                                       ('delivery', DELIVERY_SECONDS, lambda: deliver(scheduler.stop))):
                scheduler.add_job(attempt, IntervalTrigger(seconds=seconds, timezone=UTC), id=name, args=(name, job),
                                  next_run_time=datetime.now(UTC))
            await scheduler.serve(heartbeat_file)
    finally:
        await dispose_engine()


def worker(heartbeat_file: Path | None = None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    # These two write a line for every run and request.
    for name in ('apscheduler', 'httpx'):
        logging.getLogger(name).setLevel(logging.WARNING)
    asyncio.run(_worker(heartbeat_file))
