"""Backfill configured observations without replacing existing measurements."""
from clio.db.session import get_db_session
from clio.ingestion.report import JobReport
from clio.ingestion.utils.products import OBSERVATIONS


async def backfill(config, *, now) -> JobReport:
    metrics = [metric for metric, policy in config.observations.items() if policy.sources.historical]
    numeric = [metric for metric in metrics if OBSERVATIONS[metric].kind == 'numeric']
    files = [metric for metric in metrics if OBSERVATIONS[metric].kind == 'file']
    result = JobReport(details={'downloaded_measurements': 0})
    if numeric:
        from clio.backfill.numeric import backfill_numeric
        async with get_db_session() as session:
            result = await backfill_numeric(session, config, numeric, now=now)
    if files:
        from clio.ingestion.collect_files import collect_files
        report = await collect_files(config, files, now=now)
        result = result.merge(report)
    if config.goes_backfill_days:
        from clio.backfill.goes import backfill_goes
        result = result.merge(await backfill_goes(config.goes_backfill_days, now=now))
    return result


if __name__ == "__main__":
    import asyncio
    from datetime import UTC, datetime

    from clio.config import load_observation_config

    report = asyncio.run(backfill(load_observation_config(), now=datetime.now(UTC)))
    print(report)
    raise SystemExit(report.status != "complete")
