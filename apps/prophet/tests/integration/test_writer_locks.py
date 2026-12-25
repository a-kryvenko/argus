"""Writer exclusion, lost connections and atomic publication for one-shot commands."""
import asyncio

import psycopg
import pytest
from prophet.db import locks
from prophet.db.locks import GenerationBusy, generation_lock, transaction
from prophet.execution import ShutdownRequested, supervise
from prophet.services.releases.publication import ReleaseNotFound, read_release
from prophet.services.releases.recording import RunRecorder
from psycopg.errors import LockNotAvailable
from sqlalchemy import text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from tests.support.database import runtime

from .storage import recorder_database, store_product

__all__ = ['recorder_database']

pytestmark = pytest.mark.anyio


@pytest.fixture
def short_wait(monkeypatch):
    monkeypatch.setattr(locks, 'LOCK_WAIT_SECONDS', 0.2)


async def test_contender_waits_for_the_active_writer(recorder_database):
    acquired = asyncio.Event()

    async def contender():
        async with generation_lock() as writer, transaction(writer) as session:
            acquired.set()
            return await session.scalar(text('SELECT 1'))

    async with generation_lock():
        task = asyncio.create_task(contender())
        # Longer than one lock_timeout slice.
        await asyncio.sleep(1.5)
        assert not acquired.is_set()
    assert await asyncio.wait_for(task, 5) == 1


@pytest.mark.parametrize('wait_seconds', [0, 5])
async def test_lock_granted_during_timeout_is_not_leaked(recorder_database, monkeypatch, wait_seconds):
    monkeypatch.setattr(locks, 'LOCK_WAIT_SECONDS', wait_seconds)
    execute = AsyncSession.execute
    timed_out = False

    async def grant_then_time_out(session, statement, *args, **kwargs):
        nonlocal timed_out
        result = await execute(session, statement, *args, **kwargs)
        if not timed_out and 'pg_advisory_lock(' in str(statement):
            timed_out = True
            raise OperationalError(str(statement), {}, LockNotAvailable())
        return result

    monkeypatch.setattr(AsyncSession, 'execute', grant_then_time_out)
    if wait_seconds:
        async with generation_lock():
            pass
    else:
        with pytest.raises(GenerationBusy):
            async with generation_lock():
                pytest.fail('The timed out attempt must not own the lock')
    assert timed_out
    dsn, _, _ = recorder_database
    with psycopg.connect(dsn['prophet'], autocommit=True) as other:
        assert other.execute('SELECT pg_try_advisory_lock(%s,%s)', locks.GENERATION_LOCK).fetchone()[0]


async def test_shutdown_interrupts_lock_wait(recorder_database):
    async def contender():
        async with generation_lock():
            pytest.fail('Competing writer acquired the lock')

    async with generation_lock():
        with supervise() as stopped:
            task = asyncio.create_task(contender())
            await asyncio.sleep(0.2)
            stopped.set()
            done, _ = await asyncio.wait([task], timeout=5)
    assert done and isinstance(task.exception(), ShutdownRequested)


async def test_independent_sessions_cannot_generate_concurrently(recorder_database, short_wait):
    async with generation_lock() as writer:
        async def contender():
            async with generation_lock():
                pytest.fail('Competing writer acquired the lock')
        with pytest.raises(GenerationBusy):
            await asyncio.wait_for(asyncio.create_task(contender()), 10)
    async with generation_lock() as writer, transaction(writer) as session:
        assert await session.scalar(text('SELECT 1')) == 1


async def test_disconnected_writer_cannot_publish_after_new_owner(recorder_database):
    dsn, passwords, config = recorder_database
    async with generation_lock() as writer:
        old = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
        (await store_product(old))
        async with transaction(writer) as session:
            pid = await session.scalar(text('SELECT pg_backend_pid()'))
        with psycopg.connect(dsn['prophet'], autocommit=True) as admin:
            assert admin.execute('SELECT pg_terminate_backend(%s)', (pid,)).fetchone()[0]
        with pytest.raises((SQLAlchemyError, RuntimeError)):
            (await old.finish())
        # Even a new writer in the same thread cannot rebind the old recorder.
        async with generation_lock() as replacement:
            fresh = await RunRecorder.begin('dst', 'manual', config, writer=replacement)
            await store_product(fresh)
            await fresh.finish()
        with pytest.raises((SQLAlchemyError, RuntimeError)):
            (await old.finish())
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s', (old.run_id,)).fetchone()[0] == 'interrupted'
        assert conn.execute('SELECT product FROM prophet.forecast_release ORDER BY product').fetchall() == [
            ('dst',)]
    assert (await read_release('dst')).run_id != old.run_id


async def test_publication_and_product_completion_roll_back_together(recorder_database):
    dsn, passwords, config = recorder_database
    product = 'solar-wind-speed'
    names = ('plasma_speed_quantile', 'plasma_speed_threshold')
    async with generation_lock() as writer:
        run = await RunRecorder.begin(product, 'manual', config, writer=writer)
        await store_product(run, names=names[:1])
        await store_product(run, names=names[1:], issue='2026-09-13T01:00:00+00:00')
        with pytest.raises(ValueError, match='Mixed issue times'):
            (await run.finish())
        with pytest.raises(ReleaseNotFound):
            (await read_release(product))
        with runtime(dsn, 'prophet', passwords) as conn:
            assert conn.execute('SELECT status,finished_at FROM prophet.forecast_run').fetchone() == ('running', None)
    async with generation_lock() as replacement:
        fresh = await RunRecorder.begin(product, 'manual', config, writer=replacement)
        await store_product(fresh, names=names)
        await fresh.finish()
    assert (await read_release(product)).run_id == fresh.run_id


async def test_verification_excludes_generation_and_cleanup(recorder_database, short_wait):
    from prophet.db.locks import retention_lock, verification_lock

    acquired, release = asyncio.Event(), asyncio.Event()
    async def verify():
        async with verification_lock() as writer:
            async with transaction(writer) as session:
                await session.execute(text('SELECT 1'))
            acquired.set()
            await asyncio.wait_for(release.wait(), 10)
    task = asyncio.create_task(verify())
    try:
        await asyncio.wait_for(acquired.wait(), 10)
        with pytest.raises(GenerationBusy):
            async with generation_lock():
                pytest.fail('Generation overlapped verification')
        with pytest.raises(GenerationBusy):
            async with retention_lock():
                pytest.fail('Cleanup overlapped verification')
    finally:
        release.set()
        await task
    async with retention_lock() as writer, transaction(writer) as session:
        await session.execute(text('SELECT 1'))


async def test_generation_excludes_verification_and_releases_locks_after_failure(recorder_database, short_wait):
    from prophet.db.locks import retention_lock, verification_lock

    with pytest.raises(ValueError, match='calculation failed'):
        async with generation_lock():
            with pytest.raises(GenerationBusy):
                async with verification_lock():
                    pytest.fail('Verification overlapped generation')
            raise ValueError('calculation failed')
    with pytest.raises(ValueError, match='verification failed'):
        async with verification_lock() as writer:
            async with transaction(writer) as session:
                await session.execute(text('SELECT 1'))
            raise ValueError('verification failed')
    # Neither the failed acquisition nor either task failure leaks a lock.
    async with generation_lock() as writer, transaction(writer) as session:
        await session.execute(text('SELECT 1'))
    async with verification_lock() as writer, transaction(writer) as session:
        await session.execute(text('SELECT 1'))
    async with retention_lock() as writer, transaction(writer) as session:
        await session.execute(text('SELECT 1'))


async def test_legacy_batch_is_readable_but_cannot_be_finished_or_republished(recorder_database):
    from prophet.services.releases.publication import publish_run

    dsn, passwords, config = recorder_database
    async with generation_lock() as writer:
        with pytest.raises(ValueError, match='one supported'):
            (await RunRecorder.begin('all', 'manual', config, writer=writer))
        run = (await RunRecorder.begin('dst', 'manual', config, writer=writer))
        (await store_product(run))
        (await run.finish())
        release = (await read_release('dst'))
        with runtime(dsn, 'prophet', passwords) as conn:
            conn.execute("UPDATE prophet.forecast_run SET product='all' WHERE id=%s", (run.run_id,))
        async with transaction(writer) as conn:
            assert (await publish_run(conn, run.run_id)) is None
        assert (await read_release('dst')) == release
        with runtime(dsn, 'prophet', passwords) as conn:
            conn.execute("UPDATE prophet.forecast_run SET status='running' WHERE id=%s", (run.run_id,))
        with pytest.raises(RuntimeError):
            (await run.finish())
        with runtime(dsn, 'prophet', passwords) as conn:
            assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s',
                                (run.run_id,)).fetchone()[0] == 'running'
        assert (await read_release('dst')) == release


async def test_cron_runs_publish_without_scheduler_slots_and_recover_crashes(recorder_database):
    dsn, passwords, config = recorder_database
    async with generation_lock() as writer:
        completed = await RunRecorder.begin('dst', 'scheduled', config, writer=writer)
        await store_product(completed)
        await completed.finish()
        interrupted = await RunRecorder.begin('hmf', 'scheduled', config, writer=writer)
    release = await read_release('dst')
    async with generation_lock():
        pass
    assert await read_release('dst') == release
    with runtime(dsn, 'prophet', passwords) as conn:
        assert conn.execute('SELECT trigger,status FROM prophet.forecast_run WHERE id=%s',
                            (completed.run_id,)).fetchone() == ('scheduled', 'succeeded')
        assert conn.execute('SELECT status FROM prophet.forecast_run WHERE id=%s', (interrupted.run_id,)).fetchone()[0] == 'interrupted'
        assert conn.execute("SELECT to_regclass('prophet.forecast_slot')").fetchone()[0] is None
        assert conn.execute("""SELECT column_name FROM information_schema.columns
            WHERE table_schema='prophet' AND table_name='forecast_run'
            AND column_name IN ('scheduled_slot','scheduled_product')""").fetchall() == []
        assert conn.execute("SELECT to_regclass('prophet.scheduled_job')").fetchone()[0] is None
