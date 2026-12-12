import asyncio
from datetime import UTC, datetime

from clio.config import load_observation_config
from clio.ingestion.report import JobReport, JobStatus


async def run_collect(metrics: list) -> JobReport:
    from clio.ingestion.collect import collect

    result = await collect(load_observation_config(), metrics, now=datetime.now(UTC))
    return result

async def run_donki(policy) -> JobReport:
    from clio.ingestion.extras.donki import collect

    return await collect(policy, now=datetime.now(UTC))

async def restore_donki() -> JobReport:
    from clio.ingestion.extras.donki import restore_legacy_polls

    while True:
        result = await restore_legacy_polls()
        if result.status != JobStatus.BUSY:
            return result
        await asyncio.sleep(5)

async def run_backfill() -> JobReport:
    from clio.ingestion.backfill import backfill

    result = await backfill(load_observation_config(), now=datetime.now(UTC))
    return result

async def run_normalize() -> JobReport:
    from clio.ingestion.normalize import refresh_normalized_observations

    result = await refresh_normalized_observations(
        load_observation_config(),
        now=datetime.now(UTC)
    )
    return result

async def run_cleanup() -> JobReport:
    from clio.ingestion.cleanup import cleanup

    result = await cleanup(load_observation_config(), now=datetime.now(UTC))
    return result
