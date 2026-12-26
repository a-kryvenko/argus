"""Exercise dashboard storage under the deployed PostgreSQL schema."""
import asyncio
import subprocess
import sys
from datetime import UTC, datetime, timedelta

import psycopg
from common.db import session
from dashboard.db.session import get_db_session
from dashboard.services.authentication import (
    LOGIN_LIMIT,
    LOGIN_WINDOW,
    reserve_login_attempt,
)
from sqlalchemy import text

from tests.support.database import ROOT
from tests.support.database import (
    database as database,  # noqa: PLC0414 - re-export the pytest fixture
)


def test_login_window_and_connection_lifetime(database, monkeypatch):
    _, _, environment = database
    for key in ('HOST', 'PORT', 'NAME', 'USER', 'PASSWORD'):
        setting = f'API_DB_{key}'
        monkeypatch.setenv(setting, environment[setting])
    subprocess.run([sys.executable, '-m', 'alembic', '-c', str(ROOT / 'apps/dashboard/alembic.ini'), 'upgrade', 'head'],
                   env=environment, cwd=ROOT, check=True, timeout=60)

    async def check():
        await session.dispose_engine()
        engine = session.get_engine('api')
        current = datetime(2026, 11, 25, 12, 15, tzinfo=UTC)
        try:
            async with get_db_session() as db:
                assert engine.pool.checkedout() == 0
                await db.execute(text('SELECT 1'))
                assert engine.pool.checkedout() == 1
                await db.commit()
                assert engine.pool.checkedout() == 0
                assert await reserve_login_attempt(db, 'test-reader', current) == (1, current)
                assert await reserve_login_attempt(db, 'test-reader', current - timedelta(minutes=1)) == (2, current)
                for _ in range(LOGIN_LIMIT + 2):
                    count, window = await reserve_login_attempt(db, 'test-reader', current)
                assert count == LOGIN_LIMIT + 1 and window == current
                following = current + LOGIN_WINDOW
                assert await reserve_login_attempt(db, 'test-reader', following) == (1, following)
                await db.commit()
                assert engine.pool.checkedout() == 0
        finally:
            await session.dispose_engine()

    asyncio.run(check())


def test_client_groups_migration_keeps_existing_access(database):
    dsns, _, environment = database

    def alembic(*arguments):
        subprocess.run([sys.executable, '-m', 'alembic', '-c', str(ROOT / 'apps/dashboard/alembic.ini'), *arguments],
                       env=environment, cwd=ROOT, check=True, timeout=60)

    alembic('upgrade', '20261101_drop_monitoring')
    with psycopg.connect(dsns['api'], autocommit=True) as db:
        db.execute("""INSERT INTO api.dashboard_user(id, username, password_hash, active)
            VALUES (1, 'admin', '-', true), (2, 'client', '-', true), (3, 'ungrouped', '-', true)""")
        db.execute("INSERT INTO api.dashboard_membership(user_id, group_name) VALUES (1, 'admins'), (2, 'clients')")

        def groups():
            return dict(db.execute('SELECT name, permissions FROM api.dashboard_group').fetchall())

        def memberships():
            return set(db.execute('SELECT user_id, group_name FROM api.dashboard_membership').fetchall())

        before = groups()
        alembic('upgrade', 'head')
        assert groups() == {
            'admins': ['users.manage', 'project_monitoring.read', 'drag_risk.access', 'gic_risk.access'],
            'free': [], 'commercial': [], 'constellations': ['drag_risk.access'], 'energy': ['gic_risk.access'],
        }
        assert memberships() == {(1, 'admins'), (2, 'constellations'), (2, 'energy')}
        alembic('downgrade', '20261101_drop_monitoring')
        assert groups() == before
        assert memberships() == {(1, 'admins'), (2, 'clients')}
