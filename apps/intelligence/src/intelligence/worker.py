"""Refresh active spacecraft profiles on a schedule."""
import asyncio
import json
import os
from datetime import UTC, datetime

from apscheduler.triggers.interval import IntervalTrigger
from common.config import load_project_config
from common.db.session import dispose_engine
from common.scheduler import WorkerScheduler


async def refresh_cycle(stop: asyncio.Event) -> None:
    if not stop.is_set() and os.getenv('INTELLIGENCE_EXPERIMENTAL_DRAG_MONITOR', 'false').lower() in ('true', '1'):
        try:
            from intelligence.monitor import refresh_profiles
            monitoring = await refresh_profiles(stop=stop)
            if monitoring['profiles']:
                print(json.dumps({'drag_monitor': monitoring}), flush=True)
        except Exception:  # noqa: BLE001 - the density advisory still runs after a drag monitoring failure.
            print(json.dumps({'drag_monitor': {'error': 'Monitoring unavailable; retry scheduled'}}), flush=True)
    if not stop.is_set():
        try:
            from intelligence.density_monitor import refresh_profiles as refresh_density
            screening = await refresh_density(stop=stop)
            if screening['profiles']:
                print(json.dumps({'density_advisory': screening}), flush=True)
        except Exception:  # noqa: BLE001 - the scheduler retries density advisories on the next cycle.
            print(json.dumps({'density_advisory': {'error': 'Monitoring unavailable; retry scheduled'}}), flush=True)


async def _worker(*, interval=60, stop=None, heartbeat_file=None):
    load_project_config()
    scheduler = WorkerScheduler(stop=stop)
    scheduler.add_job(refresh_cycle, IntervalTrigger(seconds=interval, timezone=UTC),
                      id='refresh', args=(scheduler.stop,), next_run_time=datetime.now(UTC))
    try:
        await scheduler.serve(heartbeat_file)
    finally:
        await dispose_engine()


def worker(*, interval=60, stop=None, heartbeat_file=None):
    asyncio.run(_worker(interval=interval, stop=stop, heartbeat_file=heartbeat_file))
