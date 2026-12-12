"""Move historical forecast payloads to S3 without changing release bytes."""
import asyncio
import csv
import hashlib
import logging
import zlib
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import RowMapping

from prophet.db.session import get_db_session
from prophet.services.releases.artifact_objects import (
    MAX_COMPRESSED_ARTIFACT_BYTES,
    create_artifact_object,
    decompress_artifact,
)
from prophet.services.releases.publication import artifact_from_csv
from prophet.services.releases.queries import UNPUBLISHED_FAILED_RUN

logger = logging.getLogger(__name__)


@dataclass
class StorageMigrationResult:
    migrated: int = 0
    skipped: int = 0
    failed: int = 0
    deferred: int = 0
    remaining: int = 0
    remaining_bytes: int = 0


class UnreadableLegacyArtifact(ValueError):
    """The source payload failed validation before an upload."""


async def pending_artifact_storage(deferred: list[dict[str, str]] | None = None) -> tuple[int, int, int]:
    async with get_db_session() as session:
        row = (await session.execute(text(f"""SELECT count(*),coalesce(sum(octet_length(a.csv_gzip)),0),
            count(d.run_id) FILTER (WHERE {UNPUBLISHED_FAILED_RUN})
            FROM forecast_artifact a JOIN forecast_run r ON r.id=a.run_id
            LEFT JOIN jsonb_to_recordset(:deferred) AS d(run_id uuid,name text,version text)
                ON (a.run_id,a.name,a.xmin::text)=(d.run_id,d.name,d.version)
            WHERE a.csv_gzip IS NOT NULL
        """).bindparams(bindparam('deferred', type_=JSONB)), {'deferred': deferred or []})).one()
        return row[0], row[1], row[2]


async def _batch_keys(after: tuple[UUID, str] | None, batch_size: int) -> list[tuple[UUID, str]]:
    cursor = '' if after is None else 'AND (a.run_id,a.name) > (:run_id,:name)'
    params: dict[str, int | UUID | str] = {'batch_size': batch_size}
    if after is not None:
        params.update(run_id=after[0], name=after[1])
    async with get_db_session() as session:
        # A running legacy writer may still need the old payload in publication.
        rows = (await session.execute(text(f"""SELECT a.run_id,a.name
            FROM forecast_artifact a JOIN forecast_run r ON r.id=a.run_id
            WHERE a.csv_gzip IS NOT NULL AND r.status<>'running' {cursor}
            ORDER BY a.run_id,a.name LIMIT :batch_size"""), params)).tuples()
        return [(run_id, name) for run_id, name in rows]


def _validate_source(row: RowMapping) -> datetime:
    compressed = row['csv_gzip']
    if len(compressed) > MAX_COMPRESSED_ARTIFACT_BYTES:
        raise ValueError('Compressed forecast artifact exceeds the S3 read limit')
    # Validate the source before reserving its immutable S3 key.
    content = decompress_artifact(compressed)
    if hashlib.sha256(content).hexdigest() != row['sha256']:
        raise ValueError('Forecast CSV checksum differs from the stored checksum')
    return row['issue_time'] or artifact_from_csv(row, content).issue_time()


def _upload_and_verify(row: RowMapping) -> tuple[str, datetime]:
    try:
        issue_time = _validate_source(row)
    except (ValueError, csv.Error, EOFError, OSError, zlib.error) as exc:
        raise UnreadableLegacyArtifact(str(exc)) from exc
    compressed = row['csv_gzip']
    key = create_artifact_object(row['product'], row['run_id'], row['name'], compressed, verify_upload=True)
    return key, issue_time


async def migrate_storage(*, batch_size: int) -> StorageMigrationResult:
    """Migrate finished runs, verifying objects before each short database update."""
    result = StorageMigrationResult()
    deferred = []
    after = None
    while keys := await _batch_keys(after, batch_size):
        for run_id, name in keys:
            identity = {'run_id': run_id, 'name': name}
            async with get_db_session() as session:
                row = (await session.execute(text(f"""SELECT a.run_id,a.name,r.product,a.csv_gzip,a.sha256,
                    a.row_count,a.columns,a.model_info,a.issue_time,a.xmin::text AS version,
                    ({UNPUBLISHED_FAILED_RUN}) AS may_defer
                    FROM forecast_artifact a JOIN forecast_run r ON r.id=a.run_id
                    WHERE a.run_id=:run_id AND a.name=:name AND a.csv_gzip IS NOT NULL AND r.status<>'running'
                """), identity)).mappings().first()
            if row is None:
                result.skipped += 1
                continue
            try:
                key, issue_time = await asyncio.to_thread(_upload_and_verify, row)
            except (BotoCoreError, ClientError) as exc:
                raise RuntimeError(f'Could not access forecast object storage for {run_id}/{name}') from exc
            except (ValueError, OSError) as exc:
                if isinstance(exc, UnreadableLegacyArtifact) and row['may_defer']:
                    logger.warning('Deferred unreadable artifact of failed run %s/%s: %s', run_id, name, exc)
                    deferred.append({'run_id': str(run_id), 'name': name, 'version': row['version']})
                    continue
                logger.error('Could not migrate artifact %s/%s: %s', run_id, name, exc)
                result.failed += 1
                continue
            async with get_db_session() as session, session.begin():
                # Another migration or metadata backfill may have replaced the row.
                updated = await session.execute(text("""UPDATE forecast_artifact
                    SET object_key=:key,csv_gzip=NULL,issue_time=:issue_time
                    WHERE run_id=:run_id AND name=:name AND csv_gzip IS NOT NULL AND xmin::text=:version
                """), {**identity, 'key': key, 'issue_time': issue_time, 'version': row['version']})
                moved = updated.rowcount == 1
            result.migrated += int(moved)
            result.skipped += int(not moved)
        after = keys[-1]
        logger.info('Forecast artifacts migrated: %d; skipped: %d; failed: %d; deferred: %d',
                    result.migrated, result.skipped, result.failed, len(deferred))
    result.remaining, result.remaining_bytes, result.deferred = await pending_artifact_storage(deferred)
    return result
