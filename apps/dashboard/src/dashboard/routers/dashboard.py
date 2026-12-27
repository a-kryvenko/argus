# FastAPI interprets Depends and Query defaults as route metadata.
# ruff: noqa: B008
from datetime import UTC, datetime

from dashboard.db.models.dashboard import Group, Session, User
from dashboard.db.session import get_request_db_session
from dashboard.schemas.dashboard import Credentials, UserCreate, UserUpdate
from dashboard.schemas.response import success_response
from dashboard.services.authentication import (
    COOKIE,
    DUMMY_HASH,
    Principal,
    check_origin,
    cookie_options,
    current_user,
    digest,
    hash_password,
    limit_password_attempts,
    password_work,
    prune_expired_sessions,
    require,
    verify_password,
)
from dashboard.services.dashboard_users import (
    MANAGE_USERS,
    authorize_user_change,
    create_user,
    start_session,
    user_info,
    users_info,
)
from dashboard.services.dashboard_users import (
    update_user as change_user,
)
from dashboard.services.upstream import MonitoringClient
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(prefix='/dashboard', tags=['dashboard'])


@router.post('/login', dependencies=[Depends(check_origin)])
async def login(body: Credentials, request: Request, response: Response, db: AsyncSession = Depends(get_request_db_session)):
    # A username can look like another account's email; the username wins.
    account = (await db.execute(
        select(User.id, User.username, User.password_hash)
        .where(or_(User.username == body.username, User.email == body.username))
        .order_by((User.username == body.username).desc()).limit(1)
    )).one_or_none()
    # Both sign-in names count towards the same limit.
    await limit_password_attempts(db, account.username if account else body.username)
    await prune_expired_sessions(db, datetime.now(UTC))
    await db.commit()
    valid = await password_work(verify_password, body.password, account.password_hash if account else DUMMY_HASH)
    if account is None or not valid:
        raise HTTPException(401, 'Invalid username or password')

    # Confirm that the verified credentials are still current while creating
    # the session, keeping the KDF outside the database transaction.
    user = await db.scalar(select(User).where(
        User.id == account.id, User.active.is_(True), User.password_hash == account.password_hash,
    ).with_for_update())
    if user is None:
        raise HTTPException(401, 'Invalid username or password')
    return success_response(await start_session(db, user, request, response))


@router.post('/logout', dependencies=[Depends(check_origin)])
async def logout(request: Request, response: Response, db: AsyncSession = Depends(get_request_db_session)):
    token = request.cookies.get(COOKIE)
    if token:
        await db.execute(delete(Session).where(Session.token_hash == digest(token)))
        await db.commit()
    response.delete_cookie(COOKIE, **cookie_options())
    return success_response({'signed_out': True})


@router.get('/me')
async def me(user: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)):
    return success_response(await user_info(db, user))


@router.get('/groups', dependencies=[Depends(require(MANAGE_USERS))])
async def groups(db: AsyncSession = Depends(get_request_db_session)):
    rows = (await db.scalars(select(Group).order_by(Group.name))).all()
    return success_response([{'name': g.name, 'permissions': g.permissions} for g in rows])


@router.get('/users', dependencies=[Depends(require(MANAGE_USERS))])
async def users(page: int = Query(1, ge=1, le=100000), db: AsyncSession = Depends(get_request_db_session)):
    rows = (await db.scalars(select(User).order_by(User.id).offset((page-1)*50).limit(50))).all()
    return success_response({'items': await users_info(db, rows), 'total': await db.scalar(select(func.count()).select_from(User))})


@router.post('/users', dependencies=[Depends(check_origin), Depends(require(MANAGE_USERS))])
async def add_user(body: UserCreate, request: Request, db: AsyncSession = Depends(get_request_db_session)):
    password_hash = await password_work(hash_password, body.password)
    await authorize_user_change(db, request.cookies.get(COOKIE))
    return success_response(await create_user(db, body, password_hash=password_hash))


@router.patch('/users/{user_id}', dependencies=[Depends(check_origin), Depends(require(MANAGE_USERS))])
async def update_user(user_id: int, body: UserUpdate, request: Request, db: AsyncSession = Depends(get_request_db_session)):
    password_hash = await password_work(hash_password, body.password) if body.password is not None else None
    actor = await authorize_user_change(db, request.cookies.get(COOKIE))
    return success_response(await change_user(db, actor, user_id, body, password_hash))


@router.get('/project-monitoring', dependencies=[Depends(require('project_monitoring.read'))])
async def project_monitoring(response: Response, client: MonitoringClient):
    from dashboard.services.project_status import read_project_status
    response.headers['Cache-Control'] = 'no-store'
    return success_response(await read_project_status(client))
