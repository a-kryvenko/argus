"""Record new space weather events and queue their messages."""
import logging
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import delete, insert, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.db.models.dashboard import User
from dashboard.db.models.notifications import (
    Delivery,
    EmailSubscription,
    Episode,
    Event,
    PushDevice,
)
from dashboard.db.session import get_db_session
from dashboard.services.notifications.rules import (
    CME,
    STORM,
    WIND,
    Announcement,
    Arrival,
    Conditions,
    EpisodeState,
    check_cme,
    check_storm,
    check_wind,
)
from dashboard.services.notifications.sources import read_conditions

logger = logging.getLogger(__name__)
# CME predictions reach a week ahead, so older announcements cannot repeat.
CME_MEMORY = timedelta(days=8)
RETENTION = timedelta(days=30)


async def queue(db: AsyncSession, event: Announcement, now: datetime):
    """Store the event with a message for everyone subscribed at this moment."""
    event_id = await db.scalar(insert(Event).values(
        kind=event.kind, code=event.code, details=event.details, created_at=now, expires_at=event.expires_at,
    ).returning(Event.id))
    emails = (select(EmailSubscription.user_id).join(User, User.id == EmailSubscription.user_id)
              .where(EmailSubscription.kind == event.kind, User.active.is_(True), User.email_verified.is_(True)))
    devices = (await db.execute(select(PushDevice.id, PushDevice.user_id, PushDevice.kinds)
                                .join(User, User.id == PushDevice.user_id).where(User.active.is_(True)))).all()
    rows = [(user_id, None) for user_id in await db.scalars(emails)]
    rows += [(user_id, device_id) for device_id, user_id, kinds in devices if event.kind in kinds]
    if rows:
        await db.execute(insert(Delivery), [
            {'event_id': event_id, 'user_id': user_id, 'device_id': device_id, 'next_attempt_at': now}
            for user_id, device_id in rows])
    logger.info('Announced %s to %d recipients', event.code, len(rows))


async def announce(db: AsyncSession, conditions: Conditions, now: datetime):
    """Compare the conditions with what was already announced. The caller commits."""
    # Two workers may overlap during a deployment.
    await db.execute(text("SELECT pg_advisory_xact_lock(hashtext('notification_detection'))"))
    events = []
    for kind, check in ((STORM, check_storm), (WIND, check_wind)):
        row = await db.get(Episode, kind)
        state = EpisodeState(row.active_at, row.strong) if row else None
        state, found = check(conditions, state, now)
        events += found
        if state is not None:
            await db.merge(Episode(kind=kind, active_at=state.active_at, strong=state.strong))
    announced = await db.scalars(select(Event.details).where(Event.kind == CME, Event.created_at > now - CME_MEMORY))
    events += check_cme(conditions, [Arrival(item['cme_id'], datetime.fromisoformat(item['arrival_at'])) for item in announced], now)
    for event in events:
        await queue(db, event, now)
    await db.execute(delete(Event).where(Event.created_at < now - RETENTION))


async def detect(client: httpx.AsyncClient):
    conditions = await read_conditions(client)
    async with get_db_session() as db, db.begin():
        await announce(db, conditions, datetime.now(UTC))
