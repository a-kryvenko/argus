"""Notification settings and delivery against PostgreSQL."""
import asyncio
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import http_ece
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from dashboard.db.models.dashboard import User
from dashboard.db.models.notifications import Delivery, Event, PushDevice
from dashboard.db.session import get_db_session
from dashboard.services.mail import MailUnavailable
from dashboard.services.notifications import delivery, push
from dashboard.services.notifications.detection import announce
from dashboard.services.notifications.rules import Arrival, Conditions
from sqlalchemy import func, select, update

from tests.support.database import (
    database as database,  # noqa: PLC0414 - re-export the pytest fixture
)

from .test_registration import (
    PASSWORD,
    login,
    outbox,
    register,
    run,
)

__all__ = ['outbox', 'run']
ENDPOINT = 'https://fcm.googleapis.com/fcm/send/'


class Browser:
    """A push subscription that can read the messages sent to it."""

    def __init__(self, name):
        self.endpoint, self.name = ENDPOINT + name, name
        self.key, self.auth = ec.generate_private_key(ec.SECP256R1()), name.encode().ljust(16, b'.')

    def choice(self, *kinds):
        public = self.key.public_key().public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
        return {'endpoint': self.endpoint, 'p256dh': push._encode(public), 'auth': push._encode(self.auth),
                'name': self.name, 'kinds': kinds}

    def read(self, data):
        return json.loads(http_ece.decrypt(data, private_key=self.key, auth_secret=self.auth, version='aes128gcm'))


class PushService:
    def __init__(self):
        self.received, self.status = [], 201

    def post(self, endpoint, data=None, headers=None, **_):
        self.received.append((endpoint, data, headers))
        response = requests.Response()
        response.status_code = self.status
        return response


@pytest.fixture
def pushes(monkeypatch):
    monkeypatch.setenv('VAPID_PRIVATE_KEY', push.create_private_key())
    service = PushService()
    monkeypatch.setattr('requests.Session.post', lambda _, endpoint, **request: service.post(endpoint, **request))
    return service


def storm(now):
    return Conditions(kp=[(now - timedelta(minutes=minute), 5.0) for minute in range(20)])


async def detect(conditions, now=None):
    async with get_db_session() as db, db.begin():
        await announce(db, conditions, now or datetime.now(UTC))


async def deliver():
    await delivery.deliver(asyncio.Event())


async def confirm_email(email):
    async with get_db_session() as db, db.begin():
        await db.execute(update(User).where(User.email == email).values(email_verified=True))


async def count(model):
    async with get_db_session() as db:
        return await db.scalar(select(func.count()).select_from(model))


def test_a_storm_reaches_every_chosen_place_once(run, outbox, pushes):
    async def scenario(browser):
        client, other = browser(), browser()
        await register(client, 'visitor@example.com')
        await register(other, 'other@example.com')
        phone, laptop = Browser('phone'), Browser('laptop')

        refused = await client.put('notifications/email', json={'kinds': ['storm']})
        assert (refused.status_code, refused.json()['error']['message']) == (409, 'Confirm your email first')
        await confirm_email('visitor@example.com')
        await confirm_email('other@example.com')
        assert (await client.put('notifications/email', json={'kinds': ['storm', 'cme']})).status_code == 200
        assert (await client.put('notifications/device', json=phone.choice('storm'))).status_code == 200
        response = await client.put('notifications/device', json=laptop.choice('wind'))
        assert (await other.put('notifications/email', json={'kinds': ['wind']})).status_code == 200
        choices = response.json()['data']
        assert choices == (await client.get('notifications')).json()['data']
        assert choices['email'] == ['storm', 'cme']
        assert [(item['name'], item['kinds']) for item in choices['devices']] == [('phone', ['storm']), ('laptop', ['wind'])]
        assert choices['push_key'] == push.public_key()

        outbox.clear()
        now = datetime.now(UTC)
        await detect(storm(now))
        await detect(storm(now + timedelta(minutes=1)), now + timedelta(minutes=1))
        await deliver()
        await deliver()

        message, = outbox
        assert (message['To'], message['Subject']) == ('visitor@example.com', 'Geomagnetic storm in progress')
        text = message.get_content()
        assert 'Kp is 5.0: a G1 (minor) storm.' in text
        assert 'https://dashboard.test/conditions/geomagnetic-activity' in text

        (endpoint, data, headers), = pushes.received
        assert endpoint == phone.endpoint
        assert phone.read(data) == {'title': 'Geomagnetic storm in progress', 'body': 'Kp is 5.0: a G1 (minor) storm.',
                                    'at': None, 'url': '/conditions/geomagnetic-activity', 'tag': 'storm'}
        assert 0 < int(headers['ttl']) <= 3 * 3600

        # The button of the mail app posts without an account or an Origin header.
        link = urlsplit(message['List-Unsubscribe'].strip('<>'))
        token, = parse_qs(link.query)['token']
        assert link.path == '/api/v1/dashboard/notifications/unsubscribe'
        assert f'https://dashboard.test/dashboard/unsubscribe#{token}' in text
        visitor = browser()
        del visitor.headers['Origin']
        for expected in ('storm', None):
            stopped = await visitor.post('notifications/unsubscribe', params={'token': token},
                                         data={'List-Unsubscribe': 'One-Click'})
            assert (stopped.status_code, stopped.json()['data']) == (200, {'kind': expected})
        choices = (await client.get('notifications')).json()['data']
        assert choices['email'] == ['cme']
        assert len(choices['devices']) == 2
    run(scenario)


def test_failed_messages_are_retried_until_they_expire(run, outbox, pushes, monkeypatch):
    async def scenario(browser):
        client, phone = browser(), Browser('phone')
        await register(client, 'visitor@example.com')
        await client.put('notifications/device', json=phone.choice('storm', 'cme'))
        now = datetime.now(UTC)

        pushes.status = 503
        await detect(storm(now))
        for attempt in range(1, 8):
            await deliver()
            await deliver()
            assert len(pushes.received) == attempt
            async with get_db_session() as db, db.begin():
                await db.execute(update(Delivery).values(next_attempt_at=now))
        pushes.status = 201
        await deliver()
        await deliver()
        assert len(pushes.received) == 8

        # A message nobody could receive in time is not sent later.
        await detect(Conditions(arrivals=[Arrival('cme', now + timedelta(hours=5))]))
        async with get_db_session() as db, db.begin():
            await db.execute(update(Event).values(expires_at=now))
        await deliver()
        assert len(pushes.received) == 8

        # The browser revoked the subscription.
        pushes.status = 410
        await client.post('notifications/test')
        await deliver()
        assert await count(PushDevice) == 0
        assert (await client.get('notifications')).json()['data']['devices'] == []
    run(scenario)


def test_an_unavailable_mail_service_keeps_the_message(run, outbox, monkeypatch):
    async def scenario(browser):
        client = browser()
        await register(client, 'visitor@example.com')
        await confirm_email('visitor@example.com')
        await client.put('notifications/email', json={'kinds': ['storm']})
        outbox.clear()

        async def unavailable(*_, **__):
            raise MailUnavailable('TimeoutError')
        await detect(storm(datetime.now(UTC)))
        with monkeypatch.context() as patch:
            patch.setattr(delivery, 'send_mail', unavailable)
            await deliver()
        async with get_db_session() as db, db.begin():
            row = await db.scalar(select(Delivery))
            assert row.attempts == 1 and row.next_attempt_at > datetime.now(UTC)
            row.next_attempt_at = datetime.now(UTC)
        await deliver()
        assert len(outbox) == 1
    run(scenario)


def test_messages_stop_when_the_recipient_no_longer_wants_them(run, outbox, pushes):
    async def scenario(browser):
        client, phone, laptop = browser(), Browser('phone'), Browser('laptop')
        await register(client, 'visitor@example.com')
        await confirm_email('visitor@example.com')
        await client.put('notifications/email', json={'kinds': ['storm']})
        await client.put('notifications/device', json=phone.choice('storm'))
        await client.put('notifications/device', json=laptop.choice('storm'))
        outbox.clear()
        await detect(storm(datetime.now(UTC)))

        # Changes between the event and the sending.
        await client.put('notifications/email', json={'kinds': []})
        await client.put('notifications/device', json=phone.choice())
        await deliver()
        assert outbox == []
        assert [endpoint for endpoint, *_ in pushes.received] == [laptop.endpoint]

        # Another account signed in on the laptop takes the subscription over.
        other = browser()
        await register(other, 'other@example.com')
        await other.put('notifications/device', json=laptop.choice('storm'))
        assert (await client.get('notifications')).json()['data']['devices'] == []

        device, = (await other.get('notifications')).json()['data']['devices']
        assert (await client.delete(f'notifications/devices/{device["id"]}')).status_code == 200
        assert await count(PushDevice) == 1
        assert (await other.post('me/sign-out-everywhere')).status_code == 200
        assert await count(PushDevice) == 0
        assert (await login(other, 'other@example.com', PASSWORD)).status_code == 200
        assert (await other.post('me/delete', json={'current_password': PASSWORD})).status_code == 200
    run(scenario)


def test_a_test_message_reaches_the_turned_on_places(run, outbox, pushes):
    async def scenario(browser):
        client, phone = browser(), Browser('phone')
        await register(client, 'visitor@example.com')
        await confirm_email('visitor@example.com')
        assert (await client.post('notifications/test')).status_code == 409
        await client.put('notifications/email', json={'kinds': ['cme']})
        await client.put('notifications/device', json=phone.choice('storm'))
        outbox.clear()
        response = await client.post('notifications/test')
        assert response.json()['data'] == {'queued': 2}
        await deliver()
        message, = outbox
        assert message['Subject'] == 'Test notification'
        assert message['List-Unsubscribe'] is None
        assert phone.read(pushes.received[0][1])['title'] == 'Test notification'
    run(scenario)


def test_only_a_signed_in_user_of_the_site_changes_settings(run, pushes):
    async def scenario(browser):
        client, phone = browser(), Browser('phone')
        assert (await client.get('notifications')).status_code == 401
        assert (await client.put('notifications/device', json=phone.choice('storm'))).status_code == 401
        await register(client, 'visitor@example.com')
        foreign = {'Origin': 'https://example.org'}
        assert (await client.put('notifications/device', json=phone.choice('storm'), headers=foreign)).status_code == 403
        internal = {**phone.choice('storm'), 'endpoint': 'https://intelligence.test/internal'}
        assert (await client.put('notifications/device', json=internal)).status_code == 422
        assert (await client.put('notifications/device', json=phone.choice('aurora'))).status_code == 422
        assert await count(PushDevice) == 0
    run(scenario)
