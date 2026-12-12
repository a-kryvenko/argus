"""PostgreSQL session locks for source ingestion."""
import asyncio
from contextlib import asynccontextmanager

from sqlalchemy import text

from clio.db.session import get_clio_engine

# A collector can hold a lock while it needs another connection for a write.
# Reserve write capacity in the async pool while at most five collectors hold connections.
_LOCK_CONNECTION_LIMIT = 5
_lock_connections = asyncio.Semaphore(_LOCK_CONNECTION_LIMIT)
_TRY_LOCK = text('SELECT pg_try_advisory_lock(:number)')
_UNLOCK = text('SELECT pg_advisory_unlock(:number)')


@asynccontextmanager
async def ingestion_lock(*numbers: int):
    """Acquire the lane locks on a single connection without an open transaction."""
    if _lock_connections.locked():
        yield False
        return
    async with _lock_connections, get_clio_engine().connect() as connection:
        connection = await connection.execution_options(isolation_level='AUTOCOMMIT')
        acquired = []
        try:
            for number in numbers:
                try:
                    locked = await connection.scalar(_TRY_LOCK, {'number': number})
                except BaseException:
                    # Cancellation can leave the result of the SQL call unknown.
                    await connection.invalidate()
                    raise
                if not locked:
                    break
                acquired.append(number)
            yield len(acquired) == len(numbers)
        finally:
            if not connection.invalidated:
                try:
                    for number in reversed(acquired):
                        await connection.execute(_UNLOCK, {'number': number})
                except BaseException:
                    await connection.invalidate()
                    raise
