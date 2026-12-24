"""Publish a snapshot only once its immutable original is available."""

import asyncio
import hashlib
import logging
from datetime import timedelta
from uuid import UUID

from common.data import datamanager
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from clio.config import load_observation_config
from clio.db.models.file import File
from clio.db.models.raw_observation import RawObservation
from clio.db.models.raw_snapshot import RawSnapshot
from clio.db.session import get_db_session
from clio.ingestion.utils.file_observations import file_is_referenced
from clio.ouroboros.scouts import Snapshot

logger = logging.getLogger(__name__)
PREFIX = "observations/snapshots/"
# Serialize snapshot replacement and deletion of unreferenced objects.
LOCK = text("SELECT pg_advisory_xact_lock(730221)")


async def save_observations(observations: list[RawObservation]) -> None:
    if not observations:
        return
    config = load_observation_config()
    # Rolling feeds can correct any sample within the retention window.
    rows = [
        {"observed_at": row.observed_at, "received_at": row.received_at,
         "metric": row.metric, "source": row.source, "value": row.value, "quality": row.quality,
         "spacecraft": row.spacecraft}
        for row in observations
        if row.received_at - row.observed_at <= timedelta(days=config.raw_retention_days(row.metric))
    ]
    # A good -> bad -> good revision can restore the same original value.
    other = RawObservation.__table__.alias()
    quality_changed = select(other.c.id).where(
        other.c.observed_at == RawObservation.observed_at,
        other.c.metric == RawObservation.metric,
        other.c.source == RawObservation.source,
        other.c.quality != RawObservation.quality,
        other.c.received_at > RawObservation.received_at,
    ).correlate(RawObservation).exists()
    async with get_db_session() as session:
        for offset in range(0, len(rows), 1000):
            stmt = insert(RawObservation).values(rows[offset:offset + 1000])
            await session.execute(stmt.on_conflict_do_update(
                constraint="uq_observation",
                set_={name: stmt.excluded[name] for name in ("value", "received_at", "spacecraft")},
                where=((RawObservation.value != stmt.excluded.value) | quality_changed
                       | RawObservation.spacecraft.is_distinct_from(stmt.excluded.spacecraft))
                & (RawObservation.received_at <= stmt.excluded.received_at),
            ))
        await session.commit()


async def _register_file(
        session: AsyncSession,
        snapshot: Snapshot,
        checksum: str
        ) -> File:
    bucket = datamanager.bucket_name("private")
    key = f"{PREFIX}{snapshot.source}/{checksum}/original.json"
    file = await session.scalar(select(File).where(File.bucket == bucket, File.key == key))
    if file is None:
        file = File(bucket=bucket, key=key, timestamp=snapshot.received_at)
        session.add(file)
        await session.flush()
    
    return file

async def save_snapshot(snapshot: Snapshot) -> None:
    checksum = hashlib.sha256(snapshot.content).hexdigest()
    async with get_db_session(keep_connection=False) as session, session.begin():
        await session.execute(LOCK)
        current = await session.get(RawSnapshot, snapshot.source)
        if current and current.received_at >= snapshot.received_at:
            return

        previous_id = current.file_id if current else None
        if current is None:
            current = RawSnapshot(source=snapshot.source)
        current.received_at = snapshot.received_at
        if current.checksum == checksum:
            return

        file = await _register_file(session, snapshot, checksum)
        session.add(current)
        current.file_id = file.id
        current.checksum = checksum
        current.changed_at = snapshot.received_at
        await session.flush()
        file.timestamp = await asyncio.to_thread(
            datamanager.put_immutable_file,
            snapshot.content,
            file.bucket,
            file.key,
            content_type=snapshot.content_type,
        )

    if previous_id:
        try:
            await cleanup_snapshots(previous_id)
        except Exception:
            logger.exception("Cleanup deferred for retired snapshot %s", previous_id)


async def cleanup_snapshots(file_id: UUID | None = None) -> None:
    # Failed deletions keep their registry row for the next cleanup pass.
    async with get_db_session(keep_connection=False) as session, session.begin():
        await session.execute(LOCK)
        query = select(File).where(~file_is_referenced(File.id))

        if file_id is not None:
            query = query.where(File.id == file_id)
        else:
            query = query.where(File.key.startswith(PREFIX))
        
        for file in await session.scalars(query.limit(100)):
            if file.key.startswith(PREFIX):
                try:
                    await asyncio.to_thread(datamanager.delete_file, file.bucket, file.key)
                except Exception:
                    logger.exception("Cannot delete retired snapshot %s", file.id)
                    continue
            # Legacy originals retain their existing S3 retention policy.
            await session.delete(file)
