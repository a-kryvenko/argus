"""Registration and account settings against PostgreSQL."""
import asyncio
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest
from common.db.session import dispose_engine
from dashboard.db.models.dashboard import EmailToken, Session, User
from dashboard.db.session import get_db_session
from dashboard.main import create_app
from dashboard.schemas.dashboard import UserCreate
from dashboard.services.authentication import (
    LOGIN_LIMIT,
    MAIL_LIMIT,
    REGISTRATION_LIMIT,
)
from dashboard.services.dashboard_users import create_user
from httpx import ASGITransport, AsyncClient, MockTransport, Response
from sqlalchemy import delete, select, text, update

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


def test_an_account_signs_in_with_its_username_or_email(run):
    async def scenario(browser):
        async with get_db_session() as db:
            await create_user(db, UserCreate(username='client', password=PASSWORD))
            await create_user(db, UserCreate(username='shared@example.com', password='owner-of-the-username'))
        client = browser()
        assert (await login(client, 'client')).status_code == 200
        email = {'current_password': PASSWORD, 'email': 'client@example.com'}
        assert (await client.patch('me', json=email)).status_code == 200

        response = await login(browser(), 'Client@Example.com')
        assert response.status_code == 200, response.text
        assert response.json()['data']['username'] == 'client'
        assert (await login(browser(), 'client@example.com', 'wrong')).status_code == 401

        # Another account's email never takes over an existing username.
        email['email'] = 'shared@example.com'
        assert (await client.patch('me', json=email)).status_code == 200
        response = await login(browser(), 'shared@example.com', 'owner-of-the-username')
        assert response.json()['data']['username'] == 'shared@example.com'
        assert (await login(browser(), 'shared@example.com')).status_code == 401
    run(scenario)


def test_username_and_email_share_the_sign_in_limit(run):
    async def scenario(browser):
        async with get_db_session() as db:
            user = await create_user(db, UserCreate(username='client', password=PASSWORD))
            await db.execute(update(User).where(User.id == user['id']).values(email='client@example.com'))
            await db.commit()
        for attempt in range(LOGIN_LIMIT):
            name = ('client', 'client@example.com')[attempt % 2]
            assert (await login(browser(), name, 'wrong')).status_code == 401
        for name in ('client', 'client@example.com'):
            assert (await login(browser(), name)).status_code == 429
    run(scenario)


@pytest.fixture
def outbox(monkeypatch):
    """Collect the messages instead of handing them to an SMTP service."""
    monkeypatch.setenv('SMTP_HOST', 'smtp.test')
    monkeypatch.setenv('MAIL_FROM', 'noreply@example.com')
    messages = []
    monkeypatch.setattr('dashboard.services.mail._send', messages.append)
    return messages


def last_token(outbox, page, email):
    """Return the secret from the newest message after checking its recipient and link."""
    message = outbox[-1]
    assert message['To'] == email
    [link] = [line for line in message.get_content().splitlines() if line.startswith('https://')]
    address, token = link.split('#')
    assert address == f'{URL}/dashboard/{page}'
    return token


async def expire_links():
    async with get_db_session() as db:
        await db.execute(update(EmailToken).values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
        await db.commit()


def test_an_email_is_confirmed_only_from_its_own_account(run, outbox):
    async def scenario(browser):
        owner, other = browser(), browser()
        await register(owner, 'owner@example.com')
        token = last_token(outbox, 'confirm-email', 'owner@example.com')
        await register(other, 'other@example.com')

        async def confirm(client, value):
            return await client.post('me/confirm-email', json={'token': value})

        assert (await confirm(browser(), token)).status_code == 401
        # The link proves who reads the mailbox, not who registered the address.
        assert (await confirm(other, token)).status_code == 400
        assert (await owner.get('me')).json()['data']['email_verified'] is False
        confirmed = await confirm(owner, token)
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()['data']['email_verified'] is True
        assert (await confirm(owner, token)).status_code == 200
        assert (await owner.post('me/send-confirmation')).status_code == 409

        # A new address needs its own confirmation, and links to the previous one stop working.
        old = last_token([message for message in outbox if message['To'] == 'other@example.com'],
                         'confirm-email', 'other@example.com')
        for client, email in ((owner, 'owner2@example.com'), (other, 'other2@example.com')):
            changed = await client.patch('me', json={'current_password': PASSWORD, 'email': email})
            assert changed.json()['data']['email_verified'] is False
        assert (await confirm(other, old)).status_code == 400
        assert (await confirm(other, last_token(outbox, 'confirm-email', 'other2@example.com'))).status_code == 200

        # Only the newest link works, and not after it expires.
        previous = last_token(outbox[:-1], 'confirm-email', 'owner2@example.com')
        assert (await owner.post('me/send-confirmation')).status_code == 200
        assert (await confirm(owner, previous)).status_code == 400
        token = last_token(outbox, 'confirm-email', 'owner2@example.com')
        await expire_links()
        assert (await confirm(owner, token)).status_code == 400
        assert (await owner.get('me')).json()['data']['email_verified'] is False
    run(scenario)


def test_the_mailbox_owner_takes_an_address_back_from_a_stranger(run, outbox):
    async def scenario(browser):
        stranger, owner = browser(), browser('198.51.100.2')
        await register(stranger, 'owner@example.com')
        await stranger.post('me/send-confirmation')
        assert (await owner.post('password-reset', json={'email': 'Owner@example.com'})).status_code == 200
        token = last_token(outbox, 'reset-password', 'owner@example.com')
        body = {'token': token, 'password': 'another-long-password'}
        assert (await owner.post('password-reset/confirm', json={**body, 'token': 'guess'})).status_code == 400
        # A confirmation link is not a reset link.
        confirmation = last_token(outbox[:-1], 'confirm-email', 'owner@example.com')
        assert (await owner.post('password-reset/confirm', json={**body, 'token': confirmation})).status_code == 400
        assert (await stranger.get('me')).status_code == 200

        changed = await owner.post('password-reset/confirm', json=body)
        assert changed.status_code == 200, changed.text
        assert (await stranger.get('me')).status_code == 401
        assert (await login(stranger, 'owner@example.com')).status_code == 401
        signed_in = await login(owner, 'owner@example.com', 'another-long-password')
        assert signed_in.json()['data']['email_verified'] is True
        assert (await owner.post('password-reset/confirm', json=body)).status_code == 400
    run(scenario)


def test_a_reset_link_stops_working_when_the_account_changes(run, outbox):
    async def scenario(browser):
        client = browser()
        await register(client, 'visitor@example.com')

        async def request_link(email):
            assert (await client.post('password-reset', json={'email': email})).status_code == 200
            return last_token(outbox, 'reset-password', email)

        async def assert_void(token):
            response = await client.post('password-reset/confirm', json={'token': token, 'password': 'stolen-long-password'})
            assert response.status_code == 400

        token = await request_link('visitor@example.com')
        changed = await client.patch('me', json={'current_password': PASSWORD, 'password': 'another-long-password'})
        assert changed.status_code == 200
        await assert_void(token)

        token = await request_link('visitor@example.com')
        changed = await client.patch('me', json={'current_password': 'another-long-password', 'email': 'new@example.com'})
        assert changed.status_code == 200
        await assert_void(token)

        token = await request_link('new@example.com')
        await expire_links()
        await assert_void(token)
        assert (await login(browser(), 'new@example.com', 'another-long-password')).status_code == 200
    run(scenario)


def test_signing_out_everywhere_waits_for_a_password_reset(run, outbox):
    async def scenario(browser):
        client = browser()
        user_id = (await register(client, 'visitor@example.com')).json()['data']['id']
        await client.post('password-reset', json={'email': 'visitor@example.com'})
        async with get_db_session() as db:
            # The locks a password reset takes, in its order.
            await db.execute(select(User.id).where(User.id == user_id).with_for_update())
            await db.execute(delete(EmailToken).where(EmailToken.user_id == user_id))
            signing_out = asyncio.create_task(client.post('me/sign-out-everywhere'))
            await asyncio.sleep(0.5)
            await db.execute(text("SET LOCAL lock_timeout = '500ms'"))
            await db.execute(delete(Session).where(Session.user_id == user_id))
            await db.commit()
        assert (await signing_out).status_code == 200
        assert (await client.get('me')).status_code == 401
    run(scenario)


def test_a_reset_request_does_not_reveal_or_hand_over_accounts(run, outbox):
    async def scenario(browser):
        async with get_db_session() as db:
            await create_user(db, UserCreate(username='client', password=PASSWORD, groups=['constellations']))
        client = browser()
        await login(client, 'client')
        await client.patch('me', json={'current_password': PASSWORD, 'email': 'client@example.com'})
        confirmation = last_token(outbox, 'confirm-email', 'client@example.com')
        outbox.clear()

        # The address may be mistyped, so its owner must not get this client's access.
        unknown = await browser().post('password-reset', json={'email': 'nobody@example.com'})
        unconfirmed = await browser().post('password-reset', json={'email': 'client@example.com'})
        assert unknown.status_code == unconfirmed.status_code == 200
        assert unknown.json()['data'] == unconfirmed.json()['data']
        assert outbox == []

        assert (await client.post('me/confirm-email', json={'token': confirmation})).status_code == 200
        confirmed = await browser().post('password-reset', json={'email': 'client@example.com'})
        assert confirmed.json()['data'] == unknown.json()['data']
        assert 'new password for client:' in outbox[-1].get_content()
    run(scenario)


def test_mail_is_limited_by_network_address_and_account(run, outbox):
    async def scenario(browser):
        async def reset(email, address):
            return await browser(address).post('password-reset', json={'email': email})

        for number in range(MAIL_LIMIT):
            assert (await reset(f'person{number}@example.com', '198.51.100.1')).status_code == 200
        limited = await reset('extra@example.com', '198.51.100.1')
        assert limited.status_code == 429
        assert int(limited.headers['Retry-After']) > 0
        for number in range(MAIL_LIMIT):
            assert (await reset('target@example.com', f'198.51.100.{number + 2}')).status_code == 200
        assert (await reset('target@example.com', '198.51.100.99')).status_code == 429

        client = browser()
        await register(client, 'visitor@example.com')
        for _ in range(MAIL_LIMIT):
            assert (await client.post('me/send-confirmation')).status_code == 200
        sent = len(outbox)
        assert (await client.post('me/send-confirmation')).status_code == 429
        changed = await client.patch('me', json={'current_password': PASSWORD, 'email': 'next@example.com'})
        assert changed.status_code == 429
        assert len(outbox) == sent
        assert (await client.get('me')).json()['data']['email'] == 'visitor@example.com'
    run(scenario)


def test_registration_works_while_mail_does_not(run, outbox, monkeypatch):
    monkeypatch.setattr('dashboard.services.mail._send', Mock(side_effect=ConnectionRefusedError))

    async def scenario(browser):
        client = browser()
        assert (await register(client, 'visitor@example.com')).status_code == 200
        failed = await client.post('me/send-confirmation')
        assert failed.status_code == 503
        assert failed.json()['error']['message'] == 'We cannot send email right now. Try again later.'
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
