"""Database ownership and removal of the obsolete processing journal."""
import psycopg
import pytest
from common.db.session import dispose_engine
from intelligence.db import session as db
from sqlalchemy import text
from sqlalchemy.engine import make_url

from tests.support.database import migrate


@pytest.fixture
def intelligence_db(database, monkeypatch):
    dsn, passwords, environment = database
    migrate(environment, domains=('intelligence',))
    for key, value in environment.items():
        if key.startswith('INTELLIGENCE_DB_'):
            monkeypatch.setenv(key, value)
    return dsn['intelligence'], passwords


async def test_domain_owner_has_ddl_and_foreign_databases_reject_connections(intelligence_db):
    dsn, urls = intelligence_db
    async with db.get_db_session() as session, session.begin():
        await session.execute(text('CREATE TABLE intelligence.owner_test(id int)'))
        await session.execute(text('DROP TABLE intelligence.owner_test'))
    for domain in ('api', 'clio', 'prophet'):
        url = make_url(urls[domain]).set(database=make_url(dsn).database)
        with pytest.raises(psycopg.OperationalError):
            psycopg.connect(url.render_as_string(hide_password=False))


async def test_only_assessment_history_is_kept(intelligence_db):
    async with db.get_db_session() as session:
        for name in ('attempt', 'result'):
            assert await session.scalar(text('SELECT to_regclass(:name)'), {'name': f'intelligence.{name}'}) is None
        for name in ('forecast_input', 'density_run_input', 'density_run', 'drag_run'):
            assert await session.scalar(text('SELECT to_regclass(:name)'), {'name': f'intelligence.{name}'}) is not None


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
async def database_runtime(intelligence_db):
    try:
        yield
    finally:
        await dispose_engine()
