import argparse
import asyncio
import logging
import signal
import time
from pathlib import Path

from common.runtime import run_command
from common.scheduler import write_heartbeat

from clio.config import load_observation_config
from clio.ouroboros._storage import save_observations as _save_observations
from clio.ouroboros._storage import save_snapshot as _save_snapshot
from clio.ouroboros._utils import get_scouts as _get_scouts
from clio.ouroboros.scouts import Scout, Snapshot
from clio.ouroboros.scouts._donki import _DonkiScout

# Scout name -> current failure penalty in seconds and the earliest next poll.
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
        
        penalties[name] = (0, time.monotonic() + scout.POLL_INTERVAL)

    except Exception:
        penalty = min(penalty * 2 or 120, MAX_PENALTY)
        penalties[name] = (penalty, time.monotonic() + penalty)

        logger.exception("Scout %s failed. Retrying in %s minutes", name, penalty // 60)


async def main(stop: asyncio.Event, scouts: list[Scout]) -> None:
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


async def _report_heartbeat(stop: asyncio.Event, path: Path) -> None:
    while not stop.is_set():
        write_heartbeat(path)
        try:
            await asyncio.wait_for(stop.wait(), timeout=10)
        except TimeoutError:
            continue


async def serve(heartbeat_path: Path) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    # Load before the heartbeat starts, so a broken scout never looks healthy.
    donki_enabled = load_observation_config().solar_wind_events.enabled
    scouts = [s for s in _get_scouts() if donki_enabled or not isinstance(s, _DonkiScout)]

    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(main(stop, scouts))
        tasks.create_task(_report_heartbeat(stop, heartbeat_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--heartbeat-file", type=Path, required=True)
    options = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    run_command(lambda: asyncio.run(serve(options.heartbeat_file)))
