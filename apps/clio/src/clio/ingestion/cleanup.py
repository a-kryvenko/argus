import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timedelta

from common.data import datamanager
from sqlalchemy import and_, delete, or_, select, update

from clio.db.locks import ingestion_lock
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.measurement import Measurement
from clio.db.models.normalized_observation import NormalizedObservation
from clio.db.session import get_db_session
from clio.ingestion.report import Failure, JobReport, JobStatus
from clio.ingestion.utils.file_observations import file_is_referenced
from clio.ingestion.utils.products import OBSERVATIONS, PRODUCTS, file_lock

logger = logging.getLogger(__name__)
MAX_FILE_DELETIONS = 1000


async def cleanup(config, now: datetime) -> JobReport:
    products = [name for name, product in PRODUCTS.items() if product.kind == 'numeric']
    longer_windows = defaultdict(list)
    for metric in config.observations:
        if OBSERVATIONS[metric].kind == 'numeric':
            days = config.numeric_retention_days(metric)
            if days > config.retention.live_days:
                longer_windows[days].append(metric)
    longer_metrics = [metric for metrics in longer_windows.values() for metric in metrics]
    expired = or_(and_(Measurement.metric.not_in(longer_metrics),
                       Measurement.observed_at < now - timedelta(days=config.retention.live_days)),
                  *(and_(Measurement.metric.in_(metrics), Measurement.observed_at < now - timedelta(days=days))
                    for days, metrics in longer_windows.items()))
    async with get_db_session() as session:
        live = await session.execute(delete(Measurement).where(
            Measurement.source_product.in_(products),
            expired))
        normalized = await session.execute(delete(NormalizedObservation).where(
            NormalizedObservation.observed_at < now - timedelta(days=config.retention.normalized_days)))
        await session.commit()
    
    files = await cleanup_files(config, now)
    failures = [Failure(observation, f"{report['failed']} file deletions failed")
                for observation, report in files.items() if report['failed']]
    return JobReport(
        JobStatus.PARTIAL if failures else JobStatus.COMPLETE,
        failures=failures,
        details={'live_removed': live.rowcount, 'normalized_removed': normalized.rowcount, 'files': files},
    )


async def expire_files(observation, cutoff, *, max_files, upload_cutoff):
    counts = {'expired': 0, 'files_deleted': 0, 'failed': 0}
    async with get_db_session(keep_connection=False) as session:
        rows = (await session.execute(select(FileObservation.id, FileObservation.file_id, FileObservation.details,
            File.bucket, File.key).join(File, File.id == FileObservation.file_id)
            .where(FileObservation.observation == observation,
                   or_(FileObservation.state == FileState.DELETING,
                       and_(FileObservation.state == FileState.UPLOADING, File.timestamp < upload_cutoff),
                       and_(FileObservation.state == FileState.READY, FileObservation.observed_at < cutoff)))
            .order_by(FileObservation.observed_at).limit(max_files))).mappings().all()
    for row in rows:
        try:
            details = row['details'] or {}
            referenced = file_is_referenced(row['file_id'], excluding_observation=row['id'])
            async with get_db_session(keep_connection=False) as session, session.begin():
                if await session.scalar(select(referenced)):
                    await session.execute(delete(FileObservation).where(FileObservation.id == row['id']))
                    counts['expired'] += 1
                    continue
                # Commit the tombstone before touching storage. Failed deletes
                # remain hidden and can safely be retried.
                await session.execute(update(FileObservation).where(FileObservation.id == row['id'])
                                   .values(state=FileState.DELETING))
            for key in [*details.get('extra_files', []), row['key']]:
                await asyncio.to_thread(datamanager.delete_file, row['bucket'], key)
            async with get_db_session(keep_connection=False) as session, session.begin():
                await session.execute(delete(FileObservation).where(FileObservation.id == row['id']))
                await session.execute(delete(File).where(File.id == row['file_id'],
                    ~file_is_referenced(File.id)))
            counts['expired'] += 1
            counts['files_deleted'] += 1
        except Exception:
            counts['failed'] += 1
            logger.exception('Cannot delete expired observation %s', row['id'])
    return counts


async def cleanup_files(config, now, *, max_files=MAX_FILE_DELETIONS):
    policies = []
    for observation, policy in config.observations.items():
        definition = OBSERVATIONS[observation]
        if definition.kind != 'file':
            continue
        locks = {file_lock(source, historical=mode == 'historical')
                 for source in {*policy.sources.live, *policy.sources.historical}
                 for mode in PRODUCTS[source].modes}
        policies.append((observation, policy.retention_days, sorted(locks)))
    report = {}
    for observation, days, locks in policies:
        async with ingestion_lock(*locks) as acquired:
            if not acquired:
                report[observation] = {'busy': True, 'expired': 0, 'files_deleted': 0, 'failed': 0}
                continue
            report[observation] = await expire_files(
                observation, now-timedelta(days=days), max_files=max_files, upload_cutoff=now-timedelta(hours=1),
            )
    return report
