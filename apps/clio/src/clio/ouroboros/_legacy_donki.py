"""Import legacy DONKI file references as snapshots."""
import asyncio
import hashlib

from common.data import datamanager
from sqlalchemy import delete, func, select

from clio.db.locks import ingestion_lock
from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.raw_snapshot import RawSnapshot
from clio.db.session import get_db_session
from clio.files.storage import file_is_referenced
from clio.observationcatalog import DONKI_ENDPOINTS, DONKI_SOURCES
from clio.ouroboros._storage import LOCK as SNAPSHOT_LOCK
from clio.ouroboros.scouts import _donki as donki
from clio.products import DONKI_LOCK
from clio.report import JobReport, JobStatus

OBSERVATIONS = ['donki.' + name for name in DONKI_ENDPOINTS]


async def import_legacy(connection):
    """Register the latest legacy originals once, without retaining snapshot history."""
    latest_ids = select(FileObservation.id, func.row_number().over(
        partition_by=FileObservation.source_product,
        order_by=(FileObservation.observed_at.desc(), File.timestamp.desc(), FileObservation.id.desc())
    ).label('position')).join(File, File.id == FileObservation.file_id).where(
        FileObservation.observation.in_(OBSERVATIONS), FileObservation.state == FileState.READY).subquery()
    previous = (await connection.execute(select(FileObservation.__table__, File.bucket, File.key)
        .join(File, File.id == FileObservation.file_id)
        .join(latest_ids, latest_ids.c.id == FileObservation.id)
        .where(latest_ids.c.position == 1))).mappings().all()
    known = set(await connection.scalars(select(RawSnapshot.source)))
    for row in previous:
        source = DONKI_SOURCES[row['source_product']]
        if source in known:
            continue
        content = await asyncio.to_thread(datamanager.read_file, row['bucket'], row['key'], max_bytes=donki.MAX_BYTES)
        if hashlib.sha256(content).hexdigest() != row['sha256']:
            raise ValueError('DONKI original checksum differs from its receipt')
        donki.decode(content)
        connection.add(RawSnapshot(
            source=source,
            received_at=row['observed_at'], changed_at=row['observed_at'],
            checksum=row['sha256'], file_id=row['file_id'],
        ))
    await connection.flush()


async def delete_unreferenced_files(connection, file_ids):
    for offset in range(0, len(file_ids), 1000):
        await connection.execute(delete(File).where(File.id.in_(file_ids[offset:offset+1000]),
            ~file_is_referenced(File.id)))


async def restore_legacy_polls() -> JobReport:
    async with ingestion_lock(DONKI_LOCK) as acquired:
        if not acquired:
            return JobReport(JobStatus.BUSY)
        async with get_db_session(keep_connection=False) as connection, connection.begin():
            await connection.execute(SNAPSHOT_LOCK)
            await import_legacy(connection)
            await prune_legacy(connection)
    return JobReport()


async def prune_legacy(connection):
    # Originals stay in S3; remove retired snapshots and unreferenced registry rows.
    retired = (
        FileObservation.observation.in_([*OBSERVATIONS, 'enlil']) |
        FileObservation.source_product.in_([*DONKI_ENDPOINTS, 'noaa.enlil'])) & (
        FileObservation.state == FileState.READY)
    file_ids = (await connection.execute(delete(FileObservation).where(retired)
        .returning(FileObservation.file_id))).scalars().all()
    await delete_unreferenced_files(connection, file_ids)
