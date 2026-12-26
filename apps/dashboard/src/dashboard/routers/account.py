# FastAPI interprets Depends defaults as route metadata.
# ruff: noqa: B008
"""Self-registration and the signed-in user's own account."""
from dashboard.db.session import get_request_db_session
from dashboard.schemas.dashboard import (
    AccountUpdate,
    PasswordConfirmation,
    Registration,
)
from dashboard.schemas.response import success_response
from dashboard.services.authentication import (
    COOKIE,
    Principal,
    check_origin,
    cookie_options,
    current_user,
    hash_password,
    limit_registrations,
    password_work,
)
from dashboard.services.dashboard_users import (
    change_email,
    check_own_password,
    delete_own_account,
    lock_own_account,
    register_user,
    revoke_sessions,
    start_session,
    user_info,
)
from dashboard.services.turnstile import turnstile_keys, verify_person
from dashboard.services.upstream import TurnstileClient
from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(prefix='/dashboard', tags=['dashboard'])


@router.get('/registration')
async def registration():
    site_key, _ = turnstile_keys()
    return success_response({'site_key': site_key})


@router.post('/register', dependencies=[Depends(check_origin)])
async def register(body: Registration, request: Request, response: Response, client: TurnstileClient,
                   db: AsyncSession = Depends(get_request_db_session)):
    await verify_person(client, body.turnstile_token)
    await limit_registrations(db, request)
    password_hash = await password_work(hash_password, body.password)
    user = await register_user(db, body.email, password_hash)
    return success_response(await start_session(db, user, request, response))


@router.patch('/me', dependencies=[Depends(check_origin)])
async def update_account(body: AccountUpdate, request: Request, response: Response,
                         principal: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)):
    # Hashing is expensive, so a new password is hashed only for the confirmed owner.
    checked_hash = await check_own_password(db, principal, body.current_password)
    password_hash = await password_work(hash_password, body.password) if body.password is not None else None
    user = await lock_own_account(db, request.cookies.get(COOKIE), principal, checked_hash)
    if body.email is not None:
        await change_email(db, user, body.email)
    if password_hash is not None:
        user.password_hash = password_hash
        await revoke_sessions(db, user.id)
        return success_response(await start_session(db, user, request, response))
    result = await user_info(db, user)
    await db.commit()
    return success_response(result)


@router.post('/me/sign-out-everywhere', dependencies=[Depends(check_origin)])
async def sign_out_everywhere(response: Response, principal: Principal = Depends(current_user),
                              db: AsyncSession = Depends(get_request_db_session)):
    await revoke_sessions(db, principal.id)
    await db.commit()
    response.delete_cookie(COOKIE, **cookie_options())
    return success_response({'signed_out': True})


@router.post('/me/delete', dependencies=[Depends(check_origin)])
async def delete_account(body: PasswordConfirmation, request: Request, response: Response,
                         principal: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)):
    checked_hash = await check_own_password(db, principal, body.current_password)
    user = await lock_own_account(db, request.cookies.get(COOKIE), principal, checked_hash)
    await delete_own_account(db, user)
    response.delete_cookie(COOKIE, **cookie_options())
    return success_response({'deleted': True})
