from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from common.data import datamanager
from prophet.db.locks import GENERATION_LOCK, generation_lock
from prophet.services.releases import retention
from prophet.services.releases.recording import RunRecorder
from psycopg.types.json import Jsonb

from tests.support.database import runtime

from .storage import recorder_database, store_product

__all__ = ['recorder_database']

pytestmark = pytest.mark.anyio


async def test_artifact_cleanup_keeps_published_active_and_young_objects(recorder_database, monkeypatch):
    dsn, passwords, _ = recorder_database
    now = datetime.now(UTC)
    old = now - timedelta(days=31)
    prefix = 'prophet/forecasts/'
    retained = {}
    expired = {}
    with runtime(dsn, 'prophet', passwords) as conn:
        for label, status, date, is_expired in (
            ('published', 'succeeded', old, False),
            ('active', 'running', old, False),
            ('boundary', 'failed', now - timedelta(days=30), False),
            ('failed', 'failed', old, True),
            ('interrupted', 'interrupted', old, True),
            ('unpublished', 'succeeded', old, True),
            ('shared', 'failed', old, True),
        ):
            run_id = uuid4()
            key = retained['published'] if label == 'shared' else f'{prefix}dst/{run_id}/dst_quantile.csv.gz'
            conn.execute("""INSERT INTO prophet.forecast_run
                (id,scope,product,trigger,started_at,finished_at,status,provenance)
                VALUES (%s,'test','dst','manual',%s,%s,%s,'{}')""",
                (run_id, date, None if status == 'running' else date, status))
            conn.execute("""INSERT INTO prophet.forecast_artifact
                (run_id,name,status,created_at,object_key,sha256,row_count,columns,model_info,issue_time)
                VALUES (%s,'dst_quantile','stored',%s,%s,%s,1,'[]','{}',%s)""",
                (run_id, date, key, 'a' * 64, date))
            (expired if is_expired else retained)[label] = key
            if label == 'published':
                conn.execute("""INSERT INTO prophet.forecast_release
                    (id,product,run_id,published_at,issue_time,artifact_names)
                    VALUES (%s,'dst',%s,%s,%s,%s)""",
                    (uuid4(), run_id, date, date, Jsonb(['dst_quantile'])))

    orphan = prefix + 'genuinely-orphaned.csv.gz'
    young = prefix + 'recent-upload.csv.gz'
    outside = 'observations/untouched.csv.gz'
    listings = {key: old for key in (*retained.values(), *expired.values(), orphan, outside)}
    listings[young] = now - timedelta(hours=24)
    listings[expired['failed']] = now
    large_page = {f'{prefix}orphans/{number}.csv.gz': old for number in range(1001)}
    listings.update(large_page)

    def assert_generation_unlocked():
        with runtime(dsn, 'prophet', passwords) as conn:
            assert conn.execute('SELECT pg_try_advisory_lock(%s,%s)', GENERATION_LOCK).fetchone() == (True,)

    def pages(**_options):
        contents = [{'Key': key, 'LastModified': timestamp} for key, timestamp in listings.items()
                    if key not in large_page]
        assert_generation_unlocked()
        yield {'Contents': contents[:4]}
        assert_generation_unlocked()
        yield {'Contents': contents[4:]}
        yield {'Contents': [{'Key': key, 'LastModified': old} for key in large_page if key in listings]}

    def delete_batch(*, Bucket, Delete):
        assert_generation_unlocked()
        assert Bucket == 'argus-private'
        for item in Delete['Objects']:
            listings.pop(item['Key'])
        return {}

    paginator = Mock()
    paginator.paginate.side_effect = pages
    delete = Mock(side_effect=delete_batch)
    client = SimpleNamespace(get_paginator=Mock(return_value=paginator), delete_objects=delete)
    monkeypatch.setattr(datamanager, 'get_s3_client', lambda: client)

    expected = {'artifacts': 4, 'objects': 1005}
    assert await retention.cleanup_artifacts(now=now) == {'applied': False, **expected}
    delete.assert_not_called()
    assert await retention.cleanup_artifacts(apply=True, now=now) == {'applied': True, **expected}
    assert set(listings) == {*retained.values(), young, outside}
    assert [len(call.kwargs['Delete']['Objects']) for call in delete.call_args_list][-2:] == [1000, 1]
    paginator.paginate.assert_called_with(Bucket='argus-private', Prefix=prefix)
    with runtime(dsn, 'prophet', passwords) as conn:
        assert {row[0] for row in conn.execute('SELECT object_key FROM prophet.forecast_artifact')} == set(retained.values())
        assert conn.execute('SELECT count(*) FROM prophet.forecast_release').fetchone() == (1,)
    assert await retention.cleanup_artifacts(apply=True, now=now) == {
        'applied': True, 'artifacts': 0, 'objects': 0,
    }


async def test_failed_object_delete_can_be_retried_as_an_orphan(recorder_database, forecast_s3, monkeypatch):
    dsn, passwords, config = recorder_database
    async with generation_lock() as writer:
        run = await RunRecorder.begin('dst', 'manual', config, writer=writer)
        await store_product(run)
        await run.finish(error=ValueError('Failed test forecast'))
    now = datetime.now(UTC)
    prefix = f'prophet/forecasts/dst/{run.run_id}/'
    key = prefix + 'dst_quantile.csv.gz'
    # Scope the real SeaweedFS sweep to this test's objects.
    monkeypatch.setattr(retention, 'FORECAST_ARTIFACT_PREFIX', prefix)
    with runtime(dsn, 'prophet', passwords) as conn:
        conn.execute('UPDATE prophet.forecast_run SET finished_at=%s WHERE id=%s',
                     (now - timedelta(days=31), run.run_id))
    with monkeypatch.context() as storage:
        storage.setattr(forecast_s3, 'delete_objects', Mock(return_value={
            'Errors': [{'Key': key, 'Code': 'InternalError'}],
        }))
        with pytest.raises(RuntimeError, match='InternalError'):
            await retention.cleanup_artifacts(apply=True, now=now)
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT count(*) FROM prophet.forecast_artifact').fetchone() == (0,)
    assert datamanager.read_file('argus-private', key)
    retried = await retention.cleanup_artifacts(apply=True, now=now + timedelta(hours=25))
    assert retried == {'applied': True, 'artifacts': 0, 'objects': 1}
    with pytest.raises(FileNotFoundError):
        datamanager.read_file('argus-private', key)
