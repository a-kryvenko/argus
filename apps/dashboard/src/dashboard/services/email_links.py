"""Links that confirm an account's email or reset its password."""
import secrets
from datetime import UTC, datetime, timedelta

from fastapi import HTTPException
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.db.models.dashboard import EmailToken, User
from dashboard.services.authentication import digest, hash_password, password_work
from dashboard.services.dashboard_users import RESET, revoke_sessions, user_info

CONFIRM = 'confirm'
LIFETIMES = {CONFIRM: timedelta(days=3), RESET: timedelta(hours=1)}
INVALID_LINK = 'This link is no longer valid. Request a new one.'


async def create_link(db: AsyncSession, user: User, purpose: str, origin: str) -> str:
    """Replace the user's previous link of this purpose. The caller commits."""
    await db.execute(delete(EmailToken).where(EmailToken.user_id == user.id, EmailToken.purpose == purpose))
    token = secrets.token_urlsafe(32)
    db.add(EmailToken(user_id=user.id, purpose=purpose, token_hash=digest(token), email=user.email,
                      expires_at=datetime.now(UTC) + LIFETIMES[purpose]))
    page = {CONFIRM: 'confirm-email', RESET: 'reset-password'}[purpose]
    # Browsers do not send the part after #, so the token stays out of server logs.
    return f'{origin}/dashboard/{page}#{token}'


def confirmation_message(email: str, link: str) -> tuple[str, str, str]:
    return email, 'Confirm your email for Argus SunWatch', (
        'Open this link where you are signed in to Argus SunWatch to confirm your email:\n\n'
        f'{link}\n\n'
        'The link works for 3 days. If you have no Argus SunWatch account, ignore this message.\n')


def reset_message(email: str, username: str, link: str) -> tuple[str, str, str]:
    return email, 'Reset your Argus SunWatch password', (
        f'Open this link to choose a new password for {username}:\n\n'
        f'{link}\n\n'
        'The link works for 1 hour. If you did not ask for it, ignore this message: your password stays the same.\n')


def _valid(token: str, purpose: str):
    return (EmailToken.token_hash == digest(token), EmailToken.purpose == purpose,
            EmailToken.expires_at > datetime.now(UTC))


async def confirm_email(db: AsyncSession, user_id: int, token: str):
    """Confirm the signed-in user's email. Links of other accounts do not work here:
    otherwise the owner of an address could confirm it for a stranger who registered it."""
    user = await db.scalar(select(User).where(User.id == user_id, User.active.is_(True)).with_for_update())
    if user is None:
        raise HTTPException(401, 'Please sign in')
    if not user.email_verified:
        email = await db.scalar(delete(EmailToken).where(*_valid(token, CONFIRM), EmailToken.user_id == user.id)
                                .returning(EmailToken.email))
        if email is None or email != user.email:
            raise HTTPException(400, INVALID_LINK)
        user.email_verified = True
    result = await user_info(db, user)
    await db.commit()
    return result


async def find_resettable(db: AsyncSession, email: str) -> User | None:
    """Return the account that the owner of this address may take over with a new password."""
    user = await db.scalar(select(User).where(User.email == email, User.active.is_(True)).with_for_update())
    if user is None or user.email_verified:
        return user
    # A mistyped address must not hand someone else's named or privileged account to its owner.
    self_registered = user.username == user.email
    return user if self_registered and not (await user_info(db, user))['permissions'] else None


async def set_password_by_link(db: AsyncSession, token: str, password: str):
    # Hashing is expensive, so it needs a valid link first.
    user_id = await db.scalar(select(EmailToken.user_id).where(*_valid(token, RESET)))
    await db.commit()
    if user_id is None:
        raise HTTPException(400, INVALID_LINK)
    password_hash = await password_work(hash_password, password)
    user = await db.scalar(select(User).where(User.id == user_id, User.active.is_(True)).with_for_update())
    email = await db.scalar(delete(EmailToken).where(*_valid(token, RESET)).returning(EmailToken.email))
    if user is None or email is None or email != user.email:
        raise HTTPException(400, INVALID_LINK)
    user.password_hash = password_hash
    # The link reached this address, so it belongs to whoever sets the password.
    user.email_verified = True
    await revoke_sessions(db, user.id)
    await db.commit()
