import pytest
from common.db.session import dispose_engine

from tests.support.database import database

from .storage import forecast_s3

__all__ = ['database', 'forecast_s3']


@pytest.fixture(autouse=True)
async def database_runtime(database, anyio_backend):
    try:
        yield
    finally:
        await dispose_engine()
