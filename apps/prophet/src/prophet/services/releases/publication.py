"""Publish and read releases under the database generation_lock for writers."""
import asyncio
import csv
import logging
import zlib
from datetime import UTC, datetime
from uuid import uuid4

from common.schemas.forecast_release import (
    FAST_L1_RELEASES,
    RELEASE_ARTIFACTS,
    ForecastArtifact,
    ForecastRelease,
)
from common.schemas.forecast_status import ForecastPublication
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from prophet.db.session import get_db_session
from prophet.services.releases.artifact_objects import (
    ArtifactObjectReadError,
    decompress_artifact,
    read_artifact_object,
)
from prophet.services.releases.queries import LATEST_RELEASES, UNPUBLISHED_FAILED_RUN

logger = logging.getLogger(__name__)


class ReleaseNotFound(LookupError):
    pass


def artifact_from_csv(row, content: bytes) -> ForecastArtifact:
    return ForecastArtifact(name=row['name'], sha256=row['sha256'], row_count=row['row_count'],
                            columns=row['columns'], csv_text=content.decode('utf-8'), model_info=row['model_info'])


def _artifact(row) -> ForecastArtifact:
    key = row['object_key']
    if key is None:
        return artifact_from_csv(row, decompress_artifact(row['csv_gzip']))
    compressed = read_artifact_object(key)
    try:
        return artifact_from_csv(row, decompress_artifact(compressed))
    except (ValueError, csv.Error, EOFError, OSError, zlib.error) as exc:
        raise ArtifactObjectReadError(f'Could not decode forecast artifact object {key}') from exc


def _legacy_issue_time(row) -> datetime:
    if row['csv_gzip'] is None:
        raise ValueError('Object-backed artifact is missing its issue time')
    return artifact_from_csv(row, decompress_artifact(row['csv_gzip'])).issue_time()


async def backfill_issue_times() -> tuple[int, int, int]:
    """Fill remaining legacy metadata one payload at a time."""
    async with get_db_session() as session:
        keys = (await session.execute(text("""SELECT run_id,name FROM forecast_artifact
            WHERE status='stored' AND issue_time IS NULL ORDER BY run_id,name"""))).tuples().all()
    updated = failed = deferred = 0
    for run_id, name in keys:
        key = {'run_id': run_id, 'name': name}
        async with get_db_session() as session:
            row = (await session.execute(text(f"""SELECT a.name,a.csv_gzip,a.sha256,a.row_count,a.columns,a.model_info,
                ({UNPUBLISHED_FAILED_RUN}) AS may_defer
                FROM forecast_artifact a JOIN forecast_run r ON r.id=a.run_id
                WHERE a.run_id=:run_id AND a.name=:name AND a.issue_time IS NULL"""),
                key)).mappings().first()
        if row is None:
            continue
        try:
            issue_time = await asyncio.to_thread(_legacy_issue_time, row)
        except (ValueError, csv.Error, EOFError, OSError, zlib.error) as exc:
            if row['may_defer']:
                logger.warning('Deferred unreadable artifact of failed run %s/%s: %s', run_id, name, exc)
                deferred += 1
                continue
            logger.error('Could not backfill issue time for artifact %s/%s: %s', run_id, name, exc)
            failed += 1
            continue
        async with get_db_session() as session, session.begin():
            result = await session.execute(text("""UPDATE forecast_artifact SET issue_time=:issue_time
                WHERE run_id=:run_id AND name=:name AND issue_time IS NULL"""),
                {**key, 'issue_time': issue_time})
            updated += result.rowcount
    return updated, failed, deferred


async def publish_run(session, run_id):
    """Publish one complete product in the caller's run-completion transaction."""
    # Serializes publication decisions across old and new application versions.
    await session.execute(text("SELECT pg_advisory_xact_lock(736218, 1)"))
    query = await session.execute(text("SELECT status,started_at,product FROM forecast_run WHERE id=:run_id"), {'run_id': run_id})
    run = query.mappings().first()
    if run is None or run['status'] != 'succeeded' or run['product'] == 'all':
        return None
    # Writers validate bytes before recording issue_time. Readers check integrity again.
    # Publication uses that recorded metadata to avoid payload I/O under its transaction lock.
    query = await session.execute(text("""SELECT name,issue_time FROM forecast_artifact
        WHERE run_id=:run_id AND status='stored'"""), {'run_id': run_id})
    times = dict(query.tuples().all())
    product = run['product']
    names = RELEASE_ARTIFACTS[product]
    if not set(names).issubset(times):
        raise ValueError(f'Incomplete artifacts for {product}')
    query = await session.execute(text(f'''SELECT r.issue_time, f.started_at, r.run_id
        FROM ({LATEST_RELEASES}) r
        JOIN forecast_run f ON f.id=r.run_id WHERE r.product=:product'''), {'product': product})
    current = query.mappings().first()
    if current and current['run_id'] == run_id:
        return ForecastPublication(status='kept_current', reason='already_published')
    if current and current['started_at'] >= run['started_at']:
        return ForecastPublication(status='kept_current', reason='newer_run')
    published_at = datetime.now(UTC)
    legacy_names = [name for name in names if times[name] is None]
    if legacy_names:
        query = await session.execute(text("""SELECT name,csv_gzip,sha256,row_count,columns,model_info
            FROM forecast_artifact WHERE run_id=:run_id AND name=ANY(:names)"""),
            {'run_id': run_id, 'names': legacy_names})
        for row in query.mappings():
            times[row['name']] = await asyncio.to_thread(_legacy_issue_time, row)
    issue_time = times[names[0]]
    if any(times[name] != issue_time for name in names):
        raise ValueError('Mixed issue times in release')
    if product in FAST_L1_RELEASES and published_at < issue_time:
        raise ValueError('Fast L1 release was published before its issue')
    if current and current['issue_time'] > issue_time:
        return ForecastPublication(status='kept_current', reason='newer_issue_time')
    release_id = uuid4()
    query = await session.execute(text('''INSERT INTO forecast_release
        (id,product,run_id,published_at,issue_time,artifact_names) VALUES (:release_id,:product,:run_id,:published_at,:issue_time,:artifact_names)
        ON CONFLICT (product,run_id) DO NOTHING RETURNING id''').bindparams(
            bindparam('artifact_names', type_=JSONB)), {
                'release_id': release_id, 'product': product, 'run_id': run_id,
                'published_at': published_at, 'issue_time': issue_time, 'artifact_names': list(names),
            })
    inserted = query.mappings().first()
    if inserted is None:
        return ForecastPublication(status='kept_current', reason='already_published')
    await session.execute(text("SELECT pg_notify('prophet_release_published', :product)"), {'product': product})
    return ForecastPublication(status='published', release_id=release_id)


async def read_release(product, release_id=None):
    if product not in RELEASE_ARTIFACTS:
        raise ReleaseNotFound(product)
    async with get_db_session() as session, session.begin():
        await session.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'))
        if release_id is None:
            query = await session.execute(text(f'''SELECT r.* FROM ({LATEST_RELEASES}) r
                WHERE r.product=:product'''), {'product': product})
        else:
            query = await session.execute(text('SELECT * FROM forecast_release WHERE product=:product AND id=:release_id'), {'product': product, 'release_id': release_id})
        row = query.mappings().first()
        if row is None:
            raise ReleaseNotFound(product)
        query = await session.execute(text('''SELECT * FROM forecast_artifact
            WHERE run_id=:run_id AND name=ANY(:artifact_names) AND status='stored' ORDER BY name'''), {'run_id': row['run_id'], 'artifact_names': row['artifact_names']})
        artifacts = query.mappings().all()
    return await asyncio.to_thread(_release_from_artifacts, row, artifacts)


def _release_from_artifacts(row, artifacts):
    artifacts = [_artifact(artifact) for artifact in artifacts]
    return ForecastRelease(release_id=row['id'], product=row['product'], run_id=row['run_id'],
                           published_at=row['published_at'],
                           issue_time=row.get('issue_time') or artifacts[0].issue_time(), artifacts=artifacts)
