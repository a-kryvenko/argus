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
    REGISTRATION_LIMIT,
    REGISTRATION_WINDOW,
    reserve_attempt,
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

                async def sign_in(now):
                    return await reserve_attempt(db, 'user:reader', now, limit=LOGIN_LIMIT, length=LOGIN_WINDOW)

                async def register(now):
                    return await reserve_attempt(
                        db, 'register:198.51.100.1', now, limit=REGISTRATION_LIMIT, length=REGISTRATION_WINDOW)

                assert await sign_in(current) == (1, current)
                assert await sign_in(current - timedelta(minutes=1)) == (2, current)
                for _ in range(LOGIN_LIMIT + 2):
                    count, window = await sign_in(current)
                assert count == LOGIN_LIMIT + 1 and window == current
                following = current + LOGIN_WINDOW
                assert await sign_in(following) == (1, following)
                # Sign-ins later in the hour must not clear its registration count.
                hour = current.replace(minute=0)
                assert await register(current) == (1, hour)
                await sign_in(hour + timedelta(minutes=59))
                assert await register(hour + timedelta(minutes=59)) == (2, hour)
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
        # The registration time of earlier accounts is unknown; later ones, also from the previous release, have it.
        db.execute("INSERT INTO api.dashboard_user(id, username, password_hash, active) VALUES (4, 'later', '-', true)")
        assert db.execute("""SELECT id, email, email_verified, created_at IS NOT NULL
            FROM api.dashboard_user ORDER BY id""").fetchall() == [
                (1, None, False, False), (2, None, False, False), (3, None, False, False), (4, None, False, True)]
        alembic('downgrade', '20261101_drop_monitoring')
        assert groups() == before
        assert memberships() == {(1, 'admins'), (2, 'clients')}
