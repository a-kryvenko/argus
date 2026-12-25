"""Publish and read releases under the database generation_lock for writers."""
import asyncio
import csv
import zlib
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from prophet.db.session import get_db_session
from prophet.schemas.forecast_release import (
    FAST_L1_RELEASES,
    RELEASE_ARTIFACTS,
    ForecastArtifact,
    ForecastRelease,
)
from prophet.schemas.forecast_status import ForecastPublication
from prophet.services.releases.artifact_objects import (
    ArtifactObjectReadError,
    decompress_artifact,
    read_artifact_object,
)

# Equal issue times are ordered by the generation that started last.
LATEST_RELEASE = '''SELECT r.*,f.started_at
    FROM forecast_release r JOIN forecast_run f ON f.id=r.run_id
    WHERE r.product=:product
    ORDER BY r.issue_time DESC,f.started_at DESC,r.published_at DESC,r.id DESC LIMIT 1'''


class ReleaseNotFound(LookupError):
    pass


def _artifact_from_csv(row, content: bytes) -> ForecastArtifact:
    return ForecastArtifact(name=row['name'], sha256=row['sha256'], row_count=row['row_count'],
                            columns=row['columns'], csv_text=content.decode('utf-8'), model_info=row['model_info'])


def _artifact(row) -> ForecastArtifact:
    key = row['object_key']
    compressed = read_artifact_object(key)
    try:
        return _artifact_from_csv(row, decompress_artifact(compressed))
    except (ValueError, csv.Error, EOFError, OSError, zlib.error) as exc:
        raise ArtifactObjectReadError(f'Could not decode forecast artifact object {key}') from exc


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
    query = await session.execute(text(LATEST_RELEASE), {'product': product})
    current = query.mappings().first()
    if current and current['run_id'] == run_id:
        return ForecastPublication(status='kept_current', reason='already_published')
    if current and current['started_at'] >= run['started_at']:
        return ForecastPublication(status='kept_current', reason='newer_run')
    published_at = datetime.now(UTC)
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
            query = await session.execute(text(LATEST_RELEASE), {'product': product})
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
                           issue_time=row['issue_time'], artifacts=artifacts)
