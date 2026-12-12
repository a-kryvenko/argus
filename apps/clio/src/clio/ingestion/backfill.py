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
        from clio.ingestion.backfill_numeric import backfill_numeric
        async with get_db_session() as session:
            result = await backfill_numeric(session, config, numeric, now=now)
    if files:
        from clio.ingestion.collect_files import collect_files
        report = await collect_files(config, files, mode='backfill', now=now)
        result = result.merge(report)
    return result
