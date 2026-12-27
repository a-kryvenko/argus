"""What each user wants to be told about, and where."""
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException
from sqlalchemy import delete, func, insert, select
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.db.models.dashboard import User
from dashboard.db.models.notifications import (
    Delivery,
    EmailSubscription,
    Event,
    PushDevice,
)
from dashboard.schemas.notifications import DeviceChoice
from dashboard.services.authentication import Principal
from dashboard.services.mail import mail_configured
from dashboard.services.notifications.push import is_push_service, public_key
from dashboard.services.notifications.rules import KINDS

MAX_DEVICES = 20
TEST = 'test'


async def read_choices(db: AsyncSession, user_id: int) -> dict:
    emails = set(await db.scalars(select(EmailSubscription.kind).where(EmailSubscription.user_id == user_id)))
    devices = await db.scalars(select(PushDevice).where(PushDevice.user_id == user_id).order_by(PushDevice.id))
    return {
        'email': [kind for kind in KINDS if kind in emails],
        'devices': [{'id': device.id, 'endpoint': device.endpoint, 'name': device.name, 'kinds': device.kinds}
                    for device in devices],
        'push_key': public_key(),
    }


async def lock_user(db: AsyncSession, user_id: int):
    """Changes of one account wait for each other, so parallel requests cannot collide."""
    await db.execute(select(User.id).where(User.id == user_id).with_for_update())


async def choose_emails(db: AsyncSession, user: Principal, kinds: list[str]):
    if kinds and not user.email_verified:
        raise HTTPException(409, 'Confirm your email first')
    await lock_user(db, user.id)
    await db.execute(delete(EmailSubscription).where(
        EmailSubscription.user_id == user.id, EmailSubscription.kind.not_in(kinds)))
    for kind in kinds:
        # A kept subscription keeps its token, so links in earlier messages still work.
        await db.execute(upsert(EmailSubscription).values(
            user_id=user.id, kind=kind, unsubscribe_token=secrets.token_urlsafe(32)).on_conflict_do_nothing())


async def choose_device(db: AsyncSession, user_id: int, choice: DeviceChoice):
    """Save the browser's choices. A browser without any is forgotten."""
    await lock_user(db, user_id)
    if not choice.kinds:
        await db.execute(delete(PushDevice).where(PushDevice.user_id == user_id, PushDevice.endpoint == choice.endpoint))
        return
    if public_key() is None:
        raise HTTPException(503, 'Push notifications are unavailable')
    if not is_push_service(choice.endpoint):
        raise HTTPException(422, 'This browser uses an unsupported push service')
    others = await db.scalar(select(func.count()).select_from(PushDevice).where(
        PushDevice.user_id == user_id, PushDevice.endpoint != choice.endpoint))
    if others >= MAX_DEVICES:
        raise HTTPException(409, 'Too many devices. Remove one first.')
    values = {'user_id': user_id, 'p256dh': choice.p256dh, 'auth': choice.auth, 'name': choice.name, 'kinds': choice.kinds}
    # The browser belongs to whoever is signed in there now.
    await db.execute(upsert(PushDevice).values(endpoint=choice.endpoint, **values)
                     .on_conflict_do_update(index_elements=[PushDevice.endpoint], set_=values))


async def forget_devices(db: AsyncSession, user_id: int, device_id: int | None = None):
    """Stop push on one device, or on all of them."""
    query = delete(PushDevice).where(PushDevice.user_id == user_id)
    await db.execute(query if device_id is None else query.where(PushDevice.id == device_id))


async def unsubscribe(db: AsyncSession, token: str) -> str | None:
    """Turn off the emails this link came with. Return their type, or None when they are already off."""
    return await db.scalar(delete(EmailSubscription).where(EmailSubscription.unsubscribe_token == token)
                           .returning(EmailSubscription.kind))


async def queue_test(db: AsyncSession, user: Principal) -> int:
    """Queue a message to every place where the user turned on at least one type."""
    now = datetime.now(UTC)
    targets = list(await db.scalars(select(PushDevice.id).where(PushDevice.user_id == user.id)))
    has_email = await db.scalar(select(EmailSubscription.kind).where(EmailSubscription.user_id == user.id).limit(1))
    if has_email and user.email_verified and mail_configured():
        targets.append(None)
    if not targets:
        raise HTTPException(409, 'Turn on at least one notification first')
    event_id = await db.scalar(insert(Event).values(
        kind=TEST, code=TEST, details={}, created_at=now, expires_at=now + timedelta(hours=1)).returning(Event.id))
    await db.execute(insert(Delivery), [
        {'event_id': event_id, 'user_id': user.id, 'device_id': device_id, 'next_attempt_at': now} for device_id in targets])
    return len(targets)
