from datetime import UTC, datetime

from clio.config import load_observation_config
from clio.ingestion.report import JobReport


async def run_normalize() -> JobReport:
    from clio.ingestion.normalize import refresh_normalized_observations

    result = await refresh_normalized_observations(
        load_observation_config(),
        now=datetime.now(UTC)
    )
    return result


async def run_cleanup() -> JobReport:
    from clio.ingestion.cleanup import cleanup
    from clio.ouroboros._storage import cleanup_snapshots

    result = await cleanup(load_observation_config(), now=datetime.now(UTC))
    await cleanup_snapshots()
    return result
