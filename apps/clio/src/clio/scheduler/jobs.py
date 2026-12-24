from datetime import UTC, datetime

from clio.config import load_observation_config
from clio.report import JobReport


async def run_normalize() -> JobReport:
    from clio.normalization.normalize import refresh_normalized_observations

    result = await refresh_normalized_observations(
        load_observation_config(),
        now=datetime.now(UTC)
    )
    return result


async def run_file_backfill() -> JobReport:
    """Link originals published after scouts moved on to the next hour."""
    from clio.backfill.files import backfill_files

    return await backfill_files(load_observation_config(), now=datetime.now(UTC))


async def run_cleanup() -> JobReport:
    from clio.cleanup import cleanup
    from clio.ouroboros._storage import cleanup_snapshots

    result = await cleanup(load_observation_config(), now=datetime.now(UTC))
    await cleanup_snapshots()
    return result
