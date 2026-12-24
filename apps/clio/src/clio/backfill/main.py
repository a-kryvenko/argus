"""Backfill configured observations without replacing existing measurements."""
from clio.backfill.files import backfill_files
from clio.db.session import get_db_session
from clio.products import OBSERVATIONS
from clio.report import JobReport


async def backfill(config, *, now) -> JobReport:
    numeric = [metric for metric in config.observations if OBSERVATIONS[metric].kind == 'numeric']
    result = JobReport(details={'downloaded_measurements': 0})
    if numeric:
        from clio.backfill.numeric import backfill_numeric
        async with get_db_session() as session:
            result = await backfill_numeric(session, config, numeric, now=now)
    result = result.merge(await backfill_files(config, now=now))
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
