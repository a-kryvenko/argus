"""Upload completed temporary files and save their S3 references."""
import asyncio
import hashlib
import json
from datetime import UTC, datetime
from mimetypes import guess_type
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from common.data import datamanager
from sqlalchemy import DateTime, cast, exists, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from clio.db.models.file import File
from clio.db.models.file_observation import FileObservation, FileState
from clio.db.models.solar_wind_events import DonkiPoll
from clio.db.session import get_db_session


def file_is_referenced(file_id, *, excluding_observation=None):
    observations = select(FileObservation.id).where(FileObservation.file_id == file_id)
    if excluding_observation is not None:
        observations = observations.where(FileObservation.id != excluding_observation)
    polls = select(DonkiPoll.endpoint).where(DonkiPoll.file_id == file_id)
    return or_(exists(observations), exists(polls))


def file_rows():
    return select(FileObservation.__table__, File.timestamp.label('file_timestamp'), File.bucket, File.key).join(
        File, File.id == FileObservation.file_id)


def file_record(row):
    return {**row, 'file': {'id': row['file_id'], 'timestamp': row['file_timestamp'], 'bucket': row['bucket'], 'key': row['key']}}


def _checksum(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


async def save(path: Path, *, observation, observed_at, source_product, details=None,
         bucket=None, variants=()):
    if not isinstance(observed_at, datetime) or observed_at.tzinfo is None:
        raise ValueError('Observation time must include a timezone')
    observed_at = observed_at.astimezone(UTC)
    checksum = await asyncio.to_thread(_checksum, path)
    variants = tuple(variants)
    bucket = bucket or datamanager.bucket_name('private')
    filenames = ",".join(variant.name for variant in variants)
    identity = uuid5(NAMESPACE_URL,
                     f'{bucket}/{observation}/{source_product}/{observed_at.isoformat()}/{checksum}/{path.suffix}/{filenames}')
    prefix = f'observations/{observation}/{identity.hex}'
    key = f'{prefix}/original{path.suffix}'
    objects = [(path, key), *((variant, f'{prefix}/{variant.name}') for variant in variants)]
    if len({object_key for _, object_key in objects}) != len(objects):
        raise ValueError('Observation files must have distinct object keys')
    metadata = json.loads(json.dumps(details or {}, default=str))
    if 'extra_files' in metadata:
        raise ValueError('Reserved file manifest key')
    if len(objects) > 1:
        metadata['extra_files'] = [object_key for _, object_key in objects[1:]]

    # Reserve the manifest before upload, so cleanup can recover after a crash.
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
    if state != FileState.UPLOADING or (existing['details'] or {}).get('extra_files') != metadata.get('extra_files'):
        raise ValueError('Cannot publish an observation with a conflicting file manifest')

    for file_path, object_key in objects:
        await asyncio.to_thread(
            datamanager.put_immutable_file,
            file_path, bucket, object_key,
            content_type=guess_type(file_path.name)[0] or 'application/octet-stream',
        )

    async with get_db_session(keep_connection=False) as session, session.begin():
        changed = await session.execute(update(FileObservation).where(
            FileObservation.id == identity, FileObservation.state == FileState.UPLOADING,
        ).values(details=metadata, state=FileState.READY))
        if changed.rowcount:
            await session.execute(update(File).where(File.id == file_id).values(timestamp=datetime.now(UTC)))
        published = (await session.execute(lookup.where(FileObservation.state == FileState.READY))).mappings().one()
    return file_record(published)


async def find(observation, *, start=None, end=None, source_product=None, bucket: str | None = None, limit=None):
    statement = file_rows().where(FileObservation.observation == observation, FileObservation.state == FileState.READY)
    if start is not None:
        statement = statement.where(FileObservation.observed_at >= start)
    if end is not None:
        statement = statement.where(FileObservation.observed_at < end)
    if source_product is not None:
        statement = statement.where(FileObservation.source_product == source_product)
    if bucket is not None:
        statement = statement.where(File.bucket == bucket)
    statement = statement.order_by(FileObservation.observed_at.desc(), File.timestamp.desc())
    if limit is not None:
        statement = statement.limit(limit)
    async with get_db_session(keep_connection=False) as session:
        rows = (await session.execute(statement)).mappings().all()
    return [file_record(row) for row in rows]


async def latest_sdo_time(observation: str, sources: list[str], now: datetime, *, browse: bool) -> datetime | None:
    stamp = FileObservation.observed_at
    if browse:
        stamp = cast(FileObservation.details['source_updated_at'].as_string(), DateTime(timezone=True))
    statement = (select(stamp)
                 .where(FileObservation.observation == observation, FileObservation.source_product.in_(sources),
                        FileObservation.state == FileState.READY, stamp <= now)
                 .order_by(FileObservation.observed_at.desc(), stamp.desc()).limit(1))
    if browse:
        statement = statement.join(File, File.id == FileObservation.file_id).where(
            File.bucket == datamanager.bucket_name('public'),
        )
    async with get_db_session(keep_connection=False) as session:
        return await session.scalar(statement)
