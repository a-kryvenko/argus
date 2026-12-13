"""Expire diagnostics and clean unused forecast objects."""
import asyncio
from datetime import UTC, datetime, timedelta
from itertools import batched

from common.data import datamanager
from sqlalchemy import text

from prophet.db.locks import retention_lock, transaction
from prophet.db.session import get_db_session
from prophet.services.releases.artifact_objects import (
    FORECAST_ARTIFACT_BUCKET,
    FORECAST_ARTIFACT_PREFIX,
)

DETAIL_DAYS = 7
S3_DELETE_LIMIT = 1000
EXPIRED_DETAILS = """status <> 'running' AND started_at < :cutoff
    AND (input_snapshot IS NOT NULL OR input_sha256 IS NOT NULL
         OR provenance <> '{}'::jsonb OR error IS NOT NULL)"""
EXPIRED_ARTIFACT_RUN = """r.status <> 'running' AND coalesce(r.finished_at,r.started_at) < :run_cutoff
    AND NOT EXISTS (SELECT 1 FROM forecast_release published WHERE published.run_id=r.id)"""


def _retention_time(now: datetime | None) -> datetime:
    now = now or datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('now must include a timezone')
    return now


async def cleanup(*, apply=False, now=None, writer=None):
    now = _retention_time(now)
    cutoff = now - timedelta(days=DETAIL_DAYS)
    async with (transaction(writer) if apply else get_db_session()) as session:
        if apply:
            result = await session.execute(text(f"""UPDATE forecast_run
                SET input_snapshot=NULL,input_sha256=NULL,provenance='{{}}'::jsonb,error=NULL
                WHERE {EXPIRED_DETAILS}"""), {'cutoff': cutoff})
            count = result.rowcount
        else:
            count = await session.scalar(text(f'SELECT count(*) FROM forecast_run WHERE {EXPIRED_DETAILS}'),
                                         {'cutoff': cutoff})
    return {'applied': apply, 'before': cutoff.isoformat(), 'details': count}


async def cleanup_artifacts(*, apply: bool = False, now: datetime | None = None) -> dict[str, int | bool]:
    """Retire metadata under the writer lock, then sweep unused S3 keys."""
    now = _retention_time(now)
    run_cutoff = now - timedelta(days=30)
    orphan_cutoff = now - timedelta(hours=24)
    bucket = FORECAST_ARTIFACT_BUCKET
    client = datamanager.get_s3_client()
    paginator = client.get_paginator('list_objects_v2')
    pages = iter(paginator.paginate(Bucket=bucket, Prefix=FORECAST_ARTIFACT_PREFIX))
    # Check that listing works before changing PostgreSQL.
    page = await asyncio.to_thread(next, pages, None)

    parameters = {'run_cutoff': run_cutoff}
    if apply:
        # Commit before touching S3 so a failed deletion can be retried as an orphan.
        async with retention_lock() as writer, transaction(writer) as session:
            retired = (await session.scalars(text(f"""DELETE FROM forecast_artifact AS a USING forecast_run r
                WHERE a.run_id=r.id AND {EXPIRED_ARTIFACT_RUN} RETURNING a.object_key"""), parameters)).all()
    else:
        async with get_db_session() as session:
            retired = (await session.scalars(text(f"""SELECT a.object_key
                FROM forecast_artifact a JOIN forecast_run r ON r.id=a.run_id
                WHERE {EXPIRED_ARTIFACT_RUN}"""), parameters)).all()
    retired_keys = set(retired)

    objects = 0
    while page is not None:
        candidates = {item['Key'] for item in page.get('Contents', ())
                      if item['Key'].startswith(FORECAST_ARTIFACT_PREFIX)
                      and (item['Key'] in retired_keys or item['LastModified'] < orphan_cutoff)}
        if candidates:
            kept = '' if apply else f'AND NOT ({EXPIRED_ARTIFACT_RUN})'
            # New runs have fresh UUID keys. Existing references still protect shared keys.
            async with get_db_session() as session:
                used = (await session.scalars(text(f"""SELECT a.object_key FROM forecast_artifact a
                    JOIN forecast_run r ON r.id=a.run_id
                    WHERE a.object_key=ANY(:keys) {kept}"""),
                    {'keys': sorted(candidates), 'run_cutoff': run_cutoff})).all()
            unused = candidates.difference(used)
            if apply:
                for keys in batched(sorted(unused), S3_DELETE_LIMIT):
                    result = await asyncio.to_thread(client.delete_objects, Bucket=bucket, Delete={
                        'Objects': [{'Key': key} for key in keys], 'Quiet': True,
                    })
                    if errors := result.get('Errors'):
                        first = errors[0]
                        raise RuntimeError(f"S3 rejected {len(errors)} artifact deletions. "
                                           f"First failure: {first['Key']} ({first['Code']})")
            objects += len(unused)
        page = await asyncio.to_thread(next, pages, None)
    return {'applied': apply, 'artifacts': len(retired), 'objects': objects}
