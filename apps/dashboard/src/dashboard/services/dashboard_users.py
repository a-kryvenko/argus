"""Dashboard account changes and their session lifetime effects."""
import secrets
from datetime import UTC, datetime

from fastapi import HTTPException, Request, Response
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from dashboard.db.models.dashboard import EmailToken, Group, Membership, Session, User
from dashboard.schemas.dashboard import UserCreate, UserUpdate
from dashboard.services.authentication import (
    COOKIE,
    SESSION_LIFETIME,
    Principal,
    check_permission,
    cookie_options,
    digest,
    hash_password,
    limit_password_attempts,
    password_work,
    session_principal,
    verify_password,
)

ADMINS = 'admins'
FREE = 'free'
EMAIL_TAKEN = 'An account with this email already exists'
WRONG_PASSWORD = 'Current password is incorrect'
MANAGE_USERS = 'users.manage'
# The purpose of an email link that sets a new password.
RESET = 'reset'


async def authorize_user_change(db: AsyncSession, token: str | None) -> Principal:
    # Membership mutations share this lock. Authorize under it so a queued
    # change cannot outlive an administrator's concurrent removal.
    group = await db.scalar(select(Group.name).where(Group.name == ADMINS).with_for_update())
    if group is None:
        raise HTTPException(503, 'Dashboard user management is unavailable')
    actor = await session_principal(db, token, lock_user=True)
    await check_permission(db, actor, MANAGE_USERS)
    return actor


async def users_info(db: AsyncSession, users):
    if not users:
        return []
    groups = {user.id: [] for user in users}
    rows = await db.execute(
        select(Membership.user_id, Group).join(Group, Group.name == Membership.group_name)
        .where(Membership.user_id.in_(groups)).order_by(Membership.user_id, Group.name)
    )
    for user_id, group in rows:
        groups[user_id].append(group)
    return [
        {'id': user.id, 'username': user.username, 'active': user.active,
         'email': user.email, 'email_verified': user.email_verified, 'created_at': user.created_at,
         'groups': [group.name for group in groups[user.id]],
         'permissions': sorted({name for group in groups[user.id] for name in group.permissions})}
        for user in users
    ]


async def user_info(db: AsyncSession, user):
    return (await users_info(db, [user]))[0]


async def validate_groups(db: AsyncSession, names: list[str]) -> list[str]:
    names = sorted(set(names))
    if names:
        known = set((await db.scalars(select(Group.name).where(Group.name.in_(names)))).all())
        if set(names) != known:
            raise HTTPException(422, 'Unknown group')
    return names


async def create_user(db: AsyncSession, body: UserCreate, *, password_hash: str | None = None):
    if password_hash is None:
        password_hash = await password_work(hash_password, body.password)
    groups = await validate_groups(db, body.groups)
    statement = insert(User).values(username=body.username, password_hash=password_hash, active=True)
    user = await db.scalar(statement.on_conflict_do_nothing(index_elements=[User.username]).returning(User))
    if user is None:
        raise HTTPException(409, 'Username already exists')
    db.add_all([Membership(user_id=user.id, group_name=name) for name in groups])
    result = await user_info(db, user)
    await db.commit()
    return result


async def update_user(
        db: AsyncSession, actor: Principal, user_id: int, body: UserUpdate, password_hash: str | None):
    user = await db.scalar(select(User).where(User.id == user_id).with_for_update())
    if user is None:
        raise HTTPException(404, 'User not found')
    existing = await user_info(db, user)
    groups = await validate_groups(db, body.groups) if body.groups is not None else existing['groups']
    groups_changed = set(groups) != set(existing['groups'])
    removes_admin = ADMINS in existing['groups'] and ADMINS not in groups
    blocks_user = user.active and body.active is False
    if actor.id == user.id and (blocks_user or removes_admin):
        raise HTTPException(409, 'You cannot block yourself or remove your own admin access')
    if user.active and ADMINS in existing['groups'] and (blocks_user or removes_admin):
        others = await db.scalar(select(func.count()).select_from(User).join(Membership).where(
            User.active.is_(True), User.id != user.id, Membership.group_name == ADMINS))
        if not others:
            raise HTTPException(409, 'At least one active administrator is required')
    if body.active is not None:
        user.active = body.active
    if password_hash is not None:
        user.password_hash = password_hash
    if groups_changed:
        await db.execute(delete(Membership).where(Membership.user_id == user.id))
        db.add_all([Membership(user_id=user.id, group_name=name) for name in groups])
    if blocks_user or password_hash is not None or groups_changed:
        await revoke_sessions(db, user.id)
    result = await user_info(db, user)
    await db.commit()
    return result


async def register_user(db: AsyncSession, email: str, password_hash: str) -> User:
    statement = insert(User).values(username=email, email=email, password_hash=password_hash, active=True)
    user = await db.scalar(statement.on_conflict_do_nothing().returning(User))
    if user is None:
        raise HTTPException(409, EMAIL_TAKEN)
    db.add(Membership(user_id=user.id, group_name=FREE))
    return user


async def start_session(db: AsyncSession, user: User, request: Request, response: Response):
    """Replace the browser's session with a new one for this user and save the transaction."""
    old_token = request.cookies.get(COOKIE)
    if old_token:
        await db.execute(delete(Session).where(Session.token_hash == digest(old_token)))
    token = secrets.token_urlsafe(32)
    db.add(Session(token_hash=digest(token), user_id=user.id, expires_at=datetime.now(UTC) + SESSION_LIFETIME))
    result = await user_info(db, user)
    await db.commit()
    response.set_cookie(COOKIE, token, max_age=int(SESSION_LIFETIME.total_seconds()), **cookie_options())
    return result


async def check_own_password(db: AsyncSession, principal: Principal, password: str) -> str:
    """Return the stored hash that the signed-in user's current password matches."""
    await limit_password_attempts(db, principal.username)
    password_hash = await db.scalar(select(User.password_hash).where(User.id == principal.id))
    await db.commit()
    if password_hash is None or not await password_work(verify_password, password, password_hash):
        raise HTTPException(403, WRONG_PASSWORD)
    return password_hash


async def lock_own_account(db: AsyncSession, token: str | None, principal: Principal, checked_hash: str) -> User:
    """Lock the account unless its session or password changed since the password check."""
    await session_principal(db, token, lock_user=True)
    user = await db.scalar(select(User).where(User.id == principal.id, User.password_hash == checked_hash))
    if user is None:
        raise HTTPException(403, WRONG_PASSWORD)
    return user


async def change_email(db: AsyncSession, user: User, email: str):
    # A self-registered account keeps signing in with its email.
    if user.username == user.email:
        user.username = email
    user.email = email
    user.email_verified = False
    try:
        await db.flush()
    except IntegrityError:
        await db.rollback()
        raise HTTPException(409, EMAIL_TAKEN) from None


async def delete_own_account(db: AsyncSession, user: User):
    # Assigned access comes with data in other services, such as monitored spacecraft,
    # and may be the last administrator. The administrator closes these accounts.
    if (await user_info(db, user))['permissions']:
        raise HTTPException(409, 'This account has assigned access. Contact us to delete it.')
    await db.delete(user)
    await db.commit()


async def reset_password(db: AsyncSession, username: str, password: str):
    password_hash = await password_work(hash_password, password)
    user = await db.scalar(select(User).where(User.username == username).with_for_update())
    if user is None:
        raise ValueError('User not found')
    user.password_hash = password_hash
    await revoke_sessions(db, user.id)
    await db.commit()


async def revoke_sessions(db: AsyncSession, user_id: int):
    """Sign the user out everywhere and void a pending password reset."""
    await db.execute(delete(Session).where(Session.user_id == user_id))
    await db.execute(delete(EmailToken).where(EmailToken.user_id == user_id, EmailToken.purpose == RESET))
