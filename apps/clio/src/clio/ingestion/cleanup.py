import asyncio
import logging
from collections import defaultdict
from datetime import datetime, timedelta

from common.data import datamanager
from sqlalchemy import String, and_, case, cast, delete, or_, select, update

from clio.db.locks import ingestion_lock
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.measurement import Measurement
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.db.session import get_db_session
from clio.ingestion.hourly_files import HOURLY_LOCK
from clio.ingestion.report import Failure, JobReport, JobStatus
from clio.ingestion.utils.file_observations import file_is_referenced
from clio.ingestion.utils.products import GONG_LANE, OBSERVATIONS, PRODUCTS, SDO_LANE
from clio.ingestion.utils.slots import floor_slot
from clio.observationcatalog import FILE_METRICS, RAW_METRICS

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
        cutoff = floor_slot(now, 60) - timedelta(days=config.retention.live_days)
        longer = {metric: floor_slot(now, 60) - timedelta(days=days) for metric in RAW_METRICS
                  if (days := config.raw_retention_days(metric)) > config.retention.live_days}
        if longer:
            cutoff = case(longer, value=RawObservation.metric, else_=cutoff)
        await session.execute(delete(RawObservation).where(RawObservation.observed_at < cutoff))
        normalized = await session.execute(delete(Observation).where(
            Observation.observed_at < floor_slot(now, 60) - timedelta(days=config.retention.normalized_days)))
        await session.commit()
    
    files = await cleanup_files(config, now)
    failures = [Failure('files', f"{files['failed']} file deletions failed")] if files['failed'] else []
    return JobReport(
        JobStatus.PARTIAL if failures else JobStatus.COMPLETE,
        failures=failures,
        details={'live_removed': live.rowcount, 'normalized_removed': normalized.rowcount, 'files': files},
    )


async def expire_files(cutoff, *, max_files, upload_cutoff):
    counts = {'expired': 0, 'files_deleted': 0, 'failed': 0}
    selected = and_(
        # GOES samples and browse images are no longer collected as files.
        or_(FileObservation.observation.in_(['goes', *FILE_METRICS]),
            FileObservation.observation.regexp_match('^aia_[0-9]+_browse$')),
        ~select(Observation.id).where(
            Observation.metric == FileObservation.observation,
            Observation.value == cast(FileObservation.file_id, String),
        ).exists(),
    )
    async with get_db_session(keep_connection=False) as session:
        rows = (await session.execute(select(FileObservation.id, FileObservation.file_id, FileObservation.details,
            File.bucket, File.key).join(File, File.id == FileObservation.file_id)
            .where(selected,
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
    async with ingestion_lock(HOURLY_LOCK, GONG_LANE.lock, SDO_LANE.lock) as acquired:
        if not acquired:
            return {'busy': True, 'expired': 0, 'files_deleted': 0, 'failed': 0}
        return await expire_files(
            now-timedelta(days=config.retention.normalized_days),
            max_files=max_files, upload_cutoff=now-timedelta(hours=1),
        )
