"""Ingestion locks hold no transaction and never exhaust the connection pool."""
import asyncio

import pytest


@pytest.mark.anyio
async def test_ingestion_lock_does_not_hold_a_postgres_transaction(file_database):
    from clio.db.locks import ingestion_lock
    from sqlalchemy import text

    number = 735001
    async with ingestion_lock(number) as acquired:
        with file_database.connect() as observer:
            assert acquired
            rows = observer.scalars(text("""
                SELECT activity.state FROM pg_stat_activity activity JOIN pg_locks locks USING (pid)
                WHERE activity.datname = current_database() AND locks.locktype = 'advisory'
                  AND locks.objid = :number
            """), {'number': number}).all()
            assert rows == ['idle']


@pytest.mark.anyio
async def test_file_lock_capacity_reports_busy_without_waiting(file_database):
    from contextlib import AsyncExitStack

    from clio.db.locks import _LOCK_CONNECTION_LIMIT, ingestion_lock

    async with AsyncExitStack() as stack:
        for index in range(_LOCK_CONNECTION_LIMIT):
            assert await stack.enter_async_context(ingestion_lock(735100 + index))
        async with asyncio.timeout(1), ingestion_lock(735200) as acquired:
            assert not acquired

    async with ingestion_lock(735200) as acquired:
        assert acquired
