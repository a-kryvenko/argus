"""Send queued messages by email and push."""
import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select, update

from dashboard.db.models.dashboard import User
from dashboard.db.models.notifications import (
    Delivery,
    EmailSubscription,
    Event,
    PushDevice,
)
from dashboard.db.session import get_db_session
from dashboard.services.authentication import site_url
from dashboard.services.mail import MailUnavailable, send_mail
from dashboard.services.notifications.choices import TEST
from dashboard.services.notifications.messages import Message, describe
from dashboard.services.notifications.push import (
    DeviceGone,
    PushUnavailable,
    send_push,
)

logger = logging.getLogger(__name__)
RETRY_DELAYS = [timedelta(minutes=minutes) for minutes in (1, 5, 15, 30)]


@dataclass(frozen=True)
class Task:
    delivery_id: int
    event: Event
    user: User
    device: PushDevice | None
    unsubscribe_token: str | None


async def claim() -> Task | None:
    """Take the next message that its recipient still wants."""
    now = datetime.now(UTC)
    async with get_db_session() as db, db.begin():
        query = (select(Delivery, Event, User, PushDevice)
                 .join(Event, Event.id == Delivery.event_id).join(User, User.id == Delivery.user_id)
                 .outerjoin(PushDevice, PushDevice.id == Delivery.device_id)
                 .where(Delivery.next_attempt_at <= now, Event.expires_at > now)
                 .order_by(Delivery.next_attempt_at, Delivery.id).limit(1).with_for_update(of=Delivery, skip_locked=True))
        while (row := (await db.execute(query)).one_or_none()) is not None:
            delivery, event, user, device = row
            token = None
            if device is None and event.kind != TEST:
                token = await db.scalar(select(EmailSubscription.unsubscribe_token).where(
                    EmailSubscription.user_id == user.id, EmailSubscription.kind == event.kind))
            if device is not None:
                # The browser may have moved to another account since.
                wanted = device.user_id == user.id and (event.kind == TEST or event.kind in device.kinds)
            else:
                wanted = user.email_verified and (event.kind == TEST or token is not None)
            if not wanted or not user.active:
                await db.delete(delivery)
                await db.flush()
                continue
            # The attempt counts before sending: a crash then delays the message instead of repeating it at once.
            # The last delay repeats until the event expires.
            delivery.next_attempt_at = now + RETRY_DELAYS[min(delivery.attempts, len(RETRY_DELAYS) - 1)]
            delivery.attempts += 1
            return Task(delivery.id, event, user, device, token)
    return None


async def send_email(message: Message, email: str, unsubscribe_token: str | None):
    site = site_url()
    lines = [message.text(), '', f'Details: {site}{message.page}', '', f'Notification settings: {site}/dashboard/settings']
    unsubscribe_url = None
    if unsubscribe_token is not None:
        # The page asks for a click, because mail scanners open links.
        lines.append(f'Stop these emails: {site}/dashboard/unsubscribe#{unsubscribe_token}')
        unsubscribe_url = f'{site}/api/v1/dashboard/notifications/unsubscribe?token={unsubscribe_token}'
    await send_mail(email, message.title, '\n'.join(lines) + '\n', unsubscribe_url=unsubscribe_url)


async def send(task: Task):
    message = describe(task.event.code, task.event.details)
    if task.device is None:
        await send_email(message, task.user.email, task.unsubscribe_token)
        return
    payload = {'title': message.title, 'body': message.body, 'at': message.at, 'url': message.page, 'tag': task.event.kind}
    ttl = max(1, int((task.event.expires_at - datetime.now(UTC)).total_seconds()))
    await send_push(task.device.endpoint, task.device.p256dh, task.device.auth, payload, ttl=ttl)


async def deliver(stop: asyncio.Event):
    """Send everything that is due, one message at a time."""
    while not stop.is_set() and (task := await claim()) is not None:
        change = update(Delivery).where(Delivery.id == task.delivery_id).values(next_attempt_at=None)
        try:
            await send(task)
        except DeviceGone:
            # The endpoint check keeps a subscription the browser has just renewed.
            change = delete(PushDevice).where(PushDevice.id == task.device.id, PushDevice.endpoint == task.device.endpoint)
        except (MailUnavailable, PushUnavailable) as exc:
            logger.warning('Delivery %d of %s failed: %s', task.delivery_id, task.event.code, exc)
            continue
        async with get_db_session() as db, db.begin():
            await db.execute(change)
