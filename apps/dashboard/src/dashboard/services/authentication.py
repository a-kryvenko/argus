# FastAPI interprets Depends defaults as route metadata.
# ruff: noqa: B008
"""Dashboard credentials, sessions and permissions."""
import hashlib
import hmac
import math
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from ipaddress import IPv6Address, ip_address, ip_network

from anyio import CapacityLimiter, to_thread
from fastapi import Depends, HTTPException, Request
from sqlalchemy import case, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.db.models.dashboard import Group, LoginAttempt, Membership, Session, User
from dashboard.db.session import get_request_db_session

COOKIE = 'argus_session'
SESSION_LIFETIME = timedelta(hours=12)
LOGIN_LIMIT = 10
LOGIN_WINDOW = timedelta(minutes=15)
REGISTRATION_LIMIT = 5
REGISTRATION_WINDOW = timedelta(hours=1)
MAIL_LIMIT = 5
MAIL_WINDOW = timedelta(hours=1)
ATTEMPT_RETENTION = max(LOGIN_WINDOW, REGISTRATION_WINDOW, MAIL_WINDOW)
DRAG_RISK = 'drag_risk.access'
GIC_RISK = 'gic_risk.access'
_PASSWORD_WORKERS = CapacityLimiter(2)

# Unknown users still pay the same verification cost.
DUMMY_HASH = f"scrypt${'0' * 32}${'0' * 128}"


@dataclass(frozen=True, slots=True)
class Principal:
    id: int
    username: str
    active: bool
    email: str | None = None
    email_verified: bool = False
    created_at: datetime | None = None


def cookie_options():
    return {'httponly': True, 'secure': os.getenv('DASHBOARD_COOKIE_SECURE', 'true').lower() != 'false',
            'samesite': 'strict', 'path': '/'}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _scrypt(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode(), salt=salt.encode(), n=2**15, r=8, p=3, maxmem=64*1024*1024).hex()


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    return f'scrypt${salt}${_scrypt(password, salt)}'


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, salt, expected = encoded.split('$')
        return algorithm == 'scrypt' and hmac.compare_digest(_scrypt(password, salt), expected)
    except (ValueError, TypeError):
        return False


async def password_work(function, *args):
    return await to_thread.run_sync(function, *args, limiter=_PASSWORD_WORKERS)


def dashboard_origins() -> tuple[str, ...]:
    configured = os.getenv('DASHBOARD_ORIGINS', 'http://localhost:3000,http://127.0.0.1:3000')
    return tuple(value.strip().rstrip('/') for value in configured.split(',') if value.strip().rstrip('/'))


def site_url() -> str:
    """The address for links in messages that no request asked for."""
    return dashboard_origins()[0]


def check_origin(request: Request):
    origins = getattr(request.app.state, 'dashboard_origins', None)
    if origins is None:
        origins = dashboard_origins()
    if request.headers.get('origin', '').rstrip('/') not in origins:
        raise HTTPException(403, 'Untrusted request origin')


async def reserve_attempt(
        db: AsyncSession, key: str, now: datetime, *, limit: int, length: timedelta) -> tuple[int, datetime]:
    """Count an attempt in the current window; the count stops at limit + 1."""
    seconds = int(length.total_seconds())
    window = datetime.fromtimestamp(int(now.timestamp()) // seconds * seconds, UTC)
    stmt = insert(LoginAttempt).values(key=digest(key), window=window, count=1)
    stmt = stmt.on_conflict_do_update(index_elements=[LoginAttempt.key], set_={
        'window': func.greatest(LoginAttempt.window, stmt.excluded.window),
        'count': case(
            (LoginAttempt.window < stmt.excluded.window, 1),
            (LoginAttempt.count < limit + 1, LoginAttempt.count + 1),
            else_=limit + 1,
        ),
    })
    count, slot = (await db.execute(stmt.returning(LoginAttempt.count, LoginAttempt.window))).one()
    # Every kind of attempt shares the table, so rows are kept for the longest window.
    stale = (select(LoginAttempt.key).where(LoginAttempt.window < window - ATTEMPT_RETENTION)
             .order_by(LoginAttempt.window).limit(100).with_for_update(skip_locked=True))
    await db.execute(delete(LoginAttempt).where(LoginAttempt.key.in_(stale)).execution_options(synchronize_session=False))
    return count, slot


async def limit_attempts(db: AsyncSession, key: str, *, limit: int, length: timedelta, message: str):
    count, window = await reserve_attempt(db, key, datetime.now(UTC), limit=limit, length=length)
    await db.commit()
    if count > limit:
        retry = max(1, math.ceil((window + length - datetime.now(UTC)).total_seconds()))
        raise HTTPException(429, message, headers={'Retry-After': str(retry)})


async def limit_password_attempts(db: AsyncSession, username: str):
    # Shared account counters work across workers and client IPs. The production
    # nginx applies the per-IP limit after resolving the trusted edge proxy;
    # request.client here is the nginx peer, shared by all visitors.
    await limit_attempts(db, f'user:{username}', limit=LOGIN_LIMIT, length=LOGIN_WINDOW,
                         message='Too many sign-in attempts. Try again in 15 minutes.')


def visitor_network(request: Request) -> str:
    # nginx always replaces X-Real-IP with the visitor's address.
    address = ip_address(request.headers.get('x-real-ip') or request.client.host)
    # One IPv6 subscriber usually holds a whole /64 network.
    return str(ip_network((address, 64), strict=False) if isinstance(address, IPv6Address) else address)


async def limit_registrations(db: AsyncSession, request: Request):
    await limit_attempts(db, f'register:{visitor_network(request)}', limit=REGISTRATION_LIMIT, length=REGISTRATION_WINDOW,
                         message='Too many registrations from your network. Try again in an hour.')


async def limit_mail(db: AsyncSession, source: str):
    """Limit the messages one source, such as an account or an address, can cause."""
    await limit_attempts(db, f'mail:{source}', limit=MAIL_LIMIT, length=MAIL_WINDOW,
                         message='Too many emails requested. Try again in an hour.')


async def prune_expired_sessions(db: AsyncSession, now: datetime):
    expired = (select(Session.token_hash).where(Session.expires_at <= now)
               .order_by(Session.expires_at).limit(100).with_for_update(skip_locked=True))
    await db.execute(delete(Session).where(Session.token_hash.in_(expired)).execution_options(synchronize_session=False))


async def session_principal(db: AsyncSession, token: str | None, *, lock_user: bool = False) -> Principal:
    if not token:
        raise HTTPException(401, 'Please sign in')
    query = select(
        User.id, User.username, User.active, User.email, User.email_verified, User.created_at,
    ).join(Session, Session.user_id == User.id).where(
        Session.token_hash == digest(token), Session.expires_at > datetime.now(UTC), User.active.is_(True))
    if lock_user:
        query = query.with_for_update(of=User)
    row = (await db.execute(query)).one_or_none()
    if row is None:
        raise HTTPException(401, 'Session expired')
    return Principal(*row)


async def current_user(request: Request, db: AsyncSession = Depends(get_request_db_session)) -> Principal:
    try:
        return await session_principal(db, request.cookies.get(COOKIE))
    finally:
        await db.rollback()


async def check_permission(db: AsyncSession, user: Principal, permission: str):
    rows = await db.scalars(select(Group.permissions).join(Membership, Group.name == Membership.group_name)
                            .where(Membership.user_id == user.id))
    if not any(permission in permissions for permissions in rows.all()):
        raise HTTPException(403, 'Access denied')


def require(permission: str):
    async def dependency(
            user: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)) -> Principal:
        try:
            await check_permission(db, user, permission)
            return user
        finally:
            await db.rollback()
    return dependency
