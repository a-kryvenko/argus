import asyncio
import logging
from datetime import datetime, timedelta

from common.data import datamanager
from sqlalchemy import String, and_, case, cast, delete, or_, select, update

from clio.db.locks import ingestion_lock
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.db.session import get_db_session
from clio.files.storage import file_is_referenced
from clio.normalization.hourly_files import HOURLY_LOCK
from clio.observationcatalog import FILE_METRICS, RAW_METRICS
from clio.products import GONG_LANE, SDO_LANE
from clio.report import Failure, JobReport, JobStatus
from clio.slots import floor_slot

logger = logging.getLogger(__name__)
MAX_FILE_DELETIONS = 1000


async def cleanup(config, now: datetime) -> JobReport:
    async with get_db_session() as session:
        cutoff = floor_slot(now, 60) - timedelta(days=config.retention.live_days)
        longer = {metric: floor_slot(now, 60) - timedelta(days=days) for metric in RAW_METRICS
                  if (days := config.raw_retention_days(metric)) > config.retention.live_days}
        if longer:
            cutoff = case(longer, value=RawObservation.metric, else_=cutoff)
        live = await session.execute(delete(RawObservation).where(RawObservation.observed_at < cutoff))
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
