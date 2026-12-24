"""Upload completed temporary files and save their S3 references."""
import asyncio
import hashlib
import json
from datetime import UTC, datetime
from mimetypes import guess_type
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from common.data import datamanager
from sqlalchemy import exists, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.raw_snapshot import RawSnapshot
from clio.db.session import get_db_session


def file_is_referenced(file_id, *, excluding_observation=None):
    observations = select(FileObservation.id).where(FileObservation.file_id == file_id)
    if excluding_observation is not None:
        observations = observations.where(FileObservation.id != excluding_observation)
    polls = select(RawSnapshot.source).where(RawSnapshot.file_id == file_id)
    return or_(exists(observations), exists(polls))


def file_rows():
    return select(FileObservation.__table__, File.timestamp.label('file_timestamp'), File.bucket, File.key).join(
        File, File.id == FileObservation.file_id)


def file_record(row):
    return {**row, 'file': {'id': row['file_id'], 'timestamp': row['file_timestamp'], 'bucket': row['bucket'], 'key': row['key']}}


def _checksum(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


async def save(path: Path, *, observation, observed_at, source_product, details=None):
    if not isinstance(observed_at, datetime) or observed_at.tzinfo is None:
        raise ValueError('Observation time must include a timezone')
    observed_at = observed_at.astimezone(UTC)
    checksum = await asyncio.to_thread(_checksum, path)
    bucket = datamanager.bucket_name('private')
    # The trailing slash keeps identities of already stored files.
    identity = uuid5(NAMESPACE_URL,
                     f'{bucket}/{observation}/{source_product}/{observed_at.isoformat()}/{checksum}/{path.suffix}/')
    key = f'observations/{observation}/{identity.hex}/original{path.suffix}'
    metadata = json.loads(json.dumps(details or {}, default=str))

    # Reserve the record before upload, so cleanup can recover after a crash.
    lookup = file_rows().where(FileObservation.id == identity)
    async with get_db_session(keep_connection=False) as session, session.begin():
        await session.execute(insert(File).values(
            id=uuid4(), timestamp=datetime.now(UTC), bucket=bucket, key=key,
        ).on_conflict_do_nothing(index_elements=[File.bucket, File.key]))
        file_id = await session.scalar(select(File.id).where(File.bucket == bucket, File.key == key))
        await session.execute(insert(FileObservation).values(
            id=identity, observation=observation, observed_at=observed_at, source_product=source_product,
            file_id=file_id, sha256=checksum, details=metadata, state=FileState.UPLOADING,
        ).on_conflict_do_nothing(index_elements=[FileObservation.id]))
        existing = (await session.execute(lookup)).mappings().one()
    state = existing['state']
    if state == FileState.READY:
        return file_record(existing)
    if state != FileState.UPLOADING:
        raise ValueError('Cannot publish an observation that is being deleted')

    await asyncio.to_thread(
        datamanager.put_immutable_file, path, bucket, key,
        content_type=guess_type(path.name)[0] or 'application/octet-stream',
    )

    async with get_db_session(keep_connection=False) as session, session.begin():
        changed = await session.execute(update(FileObservation).where(
            FileObservation.id == identity, FileObservation.state == FileState.UPLOADING,
        ).values(details=metadata, state=FileState.READY))
        if changed.rowcount:
            await session.execute(update(File).where(File.id == file_id).values(timestamp=datetime.now(UTC)))
        published = (await session.execute(lookup.where(FileObservation.state == FileState.READY))).mappings().one()
    return file_record(published)
