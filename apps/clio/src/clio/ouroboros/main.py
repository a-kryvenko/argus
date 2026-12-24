import asyncio
import logging
import time

from clio.config import load_observation_config
from clio.ouroboros._legacy_donki import restore_legacy_polls as _restore_legacy_polls
from clio.ouroboros._storage import save_observations as _save_observations
from clio.ouroboros._storage import save_snapshot as _save_snapshot
from clio.ouroboros._utils import get_scouts as _get_scouts
from clio.ouroboros.scouts import Scout, Snapshot
from clio.ouroboros.scouts._donki import _DonkiScout

penalties: dict[str, tuple[int, float]] = {}
MAX_PENALTY = 60 * 60 * 6  # 6 hours

logger = logging.getLogger(__name__)


async def _run_scout(scout: Scout) -> None:
    name = scout.get_name()
    penalty, retry_at = penalties.get(name, (0, 0))

    if time.monotonic() < retry_at:
        return

    try:
        result = await asyncio.to_thread(scout.fetch)
        
        if isinstance(result, Snapshot):
            await _save_snapshot(result)
        else:
            await _save_observations(result)
        
        penalties.pop(name, None)

    except Exception:
        penalty = min(penalty * 2 or 120, MAX_PENALTY)
        penalties[name] = (penalty, time.monotonic() + penalty)

        logger.exception("Scout %s failed. Retrying in %s minutes", name, penalty // 60)


async def main(stop: asyncio.Event, *, donki_enabled: bool = True) -> None:
    scouts = [s for s in _get_scouts() if donki_enabled or not isinstance(s, _DonkiScout)]
    running: dict[Scout, asyncio.Task[None]] = {}
    async with asyncio.TaskGroup() as tasks:
        while not stop.is_set():
            try:
                for scout in scouts:
                    task = running.get(scout)
                    if task is None or task.done():
                        running[scout] = tasks.create_task(_run_scout(scout))
            except Exception:
                logger.exception("Unhandled scout error")

            try:
                await asyncio.wait_for(stop.wait(), timeout=60)
            except TimeoutError:
                continue


async def _restore_donki() -> None:
    try:
        await _restore_legacy_polls()
    except Exception:
        logger.exception("Could not restore legacy DONKI snapshots")


async def serve(stop: asyncio.Event) -> None:
    enabled = load_observation_config().solar_wind_events.enabled
    async with asyncio.TaskGroup() as tasks:
        if enabled:
            tasks.create_task(_restore_donki())
        await main(stop, donki_enabled=enabled)


if __name__ == "__main__":
    asyncio.run(serve(asyncio.Event()))
