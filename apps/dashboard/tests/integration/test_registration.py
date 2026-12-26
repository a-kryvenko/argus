"""Registration and account settings against PostgreSQL."""
import asyncio
import subprocess
import sys
from unittest.mock import Mock

import pytest
from common.db.session import dispose_engine
from dashboard.db.session import get_db_session
from dashboard.main import create_app
from dashboard.schemas.dashboard import UserCreate
from dashboard.services.authentication import LOGIN_LIMIT, REGISTRATION_LIMIT
from dashboard.services.dashboard_users import create_user
from httpx import ASGITransport, AsyncClient, MockTransport, Response

from tests.support.database import ROOT
from tests.support.database import (
    database as database,  # noqa: PLC0414 - re-export the pytest fixture
)

URL = 'https://dashboard.test'
PASSWORD = 'long-enough-password'


@pytest.fixture
def run(database, monkeypatch):
    """Run a scenario with a factory of browsers, each with its own cookies and address."""
    _, _, environment = database
    for key in ('HOST', 'PORT', 'NAME', 'USER', 'PASSWORD'):
        monkeypatch.setenv(f'API_DB_{key}', environment[f'API_DB_{key}'])
    monkeypatch.setenv('DASHBOARD_ORIGINS', URL)
    monkeypatch.setenv('TURNSTILE_SITE_KEY', 'site')
    monkeypatch.setenv('TURNSTILE_SECRET_KEY', 'secret')
    subprocess.run([sys.executable, '-m', 'alembic', '-c', str(ROOT / 'apps/dashboard/alembic.ini'), 'upgrade', 'head'],
                   env=environment, cwd=ROOT, check=True, timeout=60)

    def execute(scenario):
        async def main():
            await dispose_engine()
            app = create_app()
            async with app.router.lifespan_context(app):
                app.state.turnstile_client = AsyncClient(
                    transport=MockTransport(lambda _: Response(200, json={'success': True})))

                def browser(address='198.51.100.1'):
                    return AsyncClient(transport=ASGITransport(app=app), base_url=f'{URL}/api/v1/dashboard/',
                                       headers={'Origin': URL, 'X-Real-IP': address})
                await scenario(browser)
        asyncio.run(main())
    return execute


async def register(client, email, password=PASSWORD):
    return await client.post('register', json={'email': email, 'password': password, 'turnstile_token': 'token'})


async def login(client, username, password=PASSWORD):
    return await client.post('login', json={'username': username, 'password': password})


def test_a_visitor_registers_and_manages_the_account(run):
    async def scenario(browser):
        first, second = browser(), browser()
        response = await register(first, 'Visitor@Example.com')
        assert response.status_code == 200, response.text
        assert 'HttpOnly' in response.headers['set-cookie']
        user = (await first.get('me')).json()['data']
        assert user == response.json()['data']
        assert user['created_at'] is not None
        assert {key: user[key] for key in ('username', 'email', 'email_verified', 'groups', 'permissions')} == {
            'username': 'visitor@example.com', 'email': 'visitor@example.com', 'email_verified': False,
            'groups': ['free'], 'permissions': []}
        assert (await first.get('users')).status_code == 403

        duplicate = await register(second, 'visitor@example.com')
        assert duplicate.status_code == 409
        assert duplicate.json()['error']['message'] == 'An account with this email already exists'
        assert (await second.get('me')).status_code == 401
        assert (await login(second, 'visitor@example.com')).status_code == 200

        wrong = await first.patch('me', json={'current_password': 'wrong', 'email': 'new@example.com'})
        assert wrong.status_code == 403
        assert (await first.get('me')).json()['data']['email'] == 'visitor@example.com'
        changed = await first.patch('me', json={'current_password': PASSWORD, 'email': 'new@example.com'})
        assert changed.status_code == 200, changed.text
        assert changed.json()['data']['username'] == changed.json()['data']['email'] == 'new@example.com'

        # A new password signs out the other browser and keeps this one.
        changed = await first.patch('me', json={'current_password': PASSWORD, 'password': 'another-long-password'})
        assert changed.status_code == 200, changed.text
        assert (await first.get('me')).status_code == 200
        assert (await second.get('me')).status_code == 401
        assert (await login(second, 'new@example.com')).status_code == 401
        assert (await login(second, 'new@example.com', 'another-long-password')).status_code == 200

        assert (await first.post('me/sign-out-everywhere')).status_code == 200
        assert [(await client.get('me')).status_code for client in (first, second)] == [401, 401]

        assert (await login(first, 'new@example.com', 'another-long-password')).status_code == 200
        assert (await first.post('me/delete', json={'current_password': PASSWORD})).status_code == 403
        assert (await first.post('me/delete', json={'current_password': 'another-long-password'})).status_code == 200
        assert (await first.get('me')).status_code == 401
        assert (await register(first, 'new@example.com')).status_code == 200
    run(scenario)


def test_accounts_created_by_an_administrator_keep_their_username(run):
    async def scenario(browser):
        async with get_db_session() as db:
            await create_user(db, UserCreate(username='client', password=PASSWORD, groups=['constellations']))
        client, visitor = browser(), browser()
        assert (await login(client, 'client')).status_code == 200
        assert (await register(visitor, 'taken@example.com')).status_code == 200
        taken = await client.patch('me', json={'current_password': PASSWORD, 'email': 'taken@example.com'})
        assert taken.status_code == 409
        changed = await client.patch('me', json={'current_password': PASSWORD, 'email': 'client@example.com'})
        assert changed.status_code == 200, changed.text
        assert (changed.json()['data']['username'], changed.json()['data']['email']) == ('client', 'client@example.com')
        assert (await register(visitor, 'client@example.com')).status_code == 409
        # Monitored spacecraft belong to this account in another service.
        assert (await client.post('me/delete', json={'current_password': PASSWORD})).status_code == 409
        assert (await client.get('me')).status_code == 200
    run(scenario)


def test_registrations_are_limited_by_network(run):
    async def scenario(browser):
        for number in range(REGISTRATION_LIMIT):
            assert (await register(browser(), f'person{number}@example.com')).status_code == 200
        response = await register(browser(), 'extra@example.com')
        assert response.status_code == 429
        assert int(response.headers['Retry-After']) > 0
        assert (await login(browser(), 'extra@example.com')).status_code == 401
        assert (await register(browser('198.51.100.2'), 'extra@example.com')).status_code == 200

        # Addresses of one IPv6 /64 network count together.
        for number in range(REGISTRATION_LIMIT):
            assert (await register(browser(f'2001:db8::{number + 1}'), f'v6-{number}@example.com')).status_code == 200
        assert (await register(browser('2001:db8::ffff'), 'v6@example.com')).status_code == 429
        assert (await register(browser('2001:db8:0:1::1'), 'v6@example.com')).status_code == 200
    run(scenario)


def test_an_open_session_cannot_guess_the_password_or_occupy_password_hashing(run, monkeypatch):
    async def scenario(browser):
        client = browser()
        await register(client, 'visitor@example.com')
        hashing = Mock(side_effect=AssertionError('Only a confirmed owner may start password hashing'))
        monkeypatch.setattr('dashboard.routers.account.hash_password', hashing)
        for _ in range(LOGIN_LIMIT):
            response = await client.patch('me', json={'current_password': 'guess', 'password': 'another-long-password'})
            assert response.status_code == 403
        response = await client.patch('me', json={'current_password': PASSWORD, 'password': 'another-long-password'})
        assert response.status_code == 429
        assert (await client.post('me/delete', json={'current_password': PASSWORD})).status_code == 429
        hashing.assert_not_called()
        assert (await client.get('me')).status_code == 200
    run(scenario)
