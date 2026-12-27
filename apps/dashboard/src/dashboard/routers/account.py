# FastAPI interprets Depends defaults as route metadata.
# ruff: noqa: B008
"""Self-registration and the signed-in user's own account."""
from dashboard.db.models.dashboard import User
from dashboard.db.session import get_request_db_session
from dashboard.schemas.dashboard import (
    AccountUpdate,
    EmailLink,
    PasswordConfirmation,
    PasswordReset,
    PasswordResetRequest,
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
    limit_mail,
    limit_registrations,
    password_work,
    session_principal,
    visitor_network,
)
from dashboard.services.dashboard_users import (
    RESET,
    change_email,
    check_own_password,
    delete_own_account,
    lock_own_account,
    register_user,
    revoke_sessions,
    start_session,
    user_info,
)
from dashboard.services.email_links import (
    CONFIRM,
    confirm_email,
    confirmation_message,
    create_link,
    find_resettable,
    reset_message,
    set_password_by_link,
)
from dashboard.services.mail import (
    MailUnavailable,
    mail_configured,
    send_in_background,
    send_mail,
)
from dashboard.services.notifications.choices import forget_devices
from dashboard.services.turnstile import turnstile_keys, verify_person
from dashboard.services.upstream import TurnstileClient
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Request,
    Response,
)
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(prefix='/dashboard', tags=['dashboard'])
MAIL_UNAVAILABLE = 'We cannot send email right now. Try again later.'


def site_origin(request: Request) -> str:
    """Return the site address for links. check_origin has already matched it to the configured ones."""
    return request.headers['origin'].rstrip('/')


@router.get('/registration')
async def registration():
    site_key, _ = turnstile_keys()
    return success_response({'site_key': site_key})


@router.post('/register', dependencies=[Depends(check_origin)])
async def register(body: Registration, request: Request, response: Response, client: TurnstileClient,
                   background: BackgroundTasks, db: AsyncSession = Depends(get_request_db_session)):
    await verify_person(client, body.turnstile_token)
    await limit_registrations(db, request)
    password_hash = await password_work(hash_password, body.password)
    user = await register_user(db, body.email, password_hash)
    link = await create_link(db, user, CONFIRM, site_origin(request))
    result = await start_session(db, user, request, response)
    background.add_task(send_in_background, *confirmation_message(body.email, link))
    return success_response(result)


@router.patch('/me', dependencies=[Depends(check_origin)])
async def update_account(body: AccountUpdate, request: Request, response: Response, background: BackgroundTasks,
                         principal: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)):
    # Hashing is expensive, so a new password is hashed only for the confirmed owner.
    checked_hash = await check_own_password(db, principal, body.current_password)
    password_hash = await password_work(hash_password, body.password) if body.password is not None else None
    new_email = body.email if body.email != principal.email else None
    if new_email is not None:
        await limit_mail(db, f'account:{principal.id}')
    user = await lock_own_account(db, request.cookies.get(COOKIE), principal, checked_hash)
    if new_email is not None:
        await change_email(db, user, new_email)
        link = await create_link(db, user, CONFIRM, site_origin(request))
        background.add_task(send_in_background, *confirmation_message(new_email, link))
    if password_hash is not None:
        user.password_hash = password_hash
        await revoke_sessions(db, user.id)
        return success_response(await start_session(db, user, request, response))
    result = await user_info(db, user)
    await db.commit()
    return success_response(result)


@router.post('/me/send-confirmation', dependencies=[Depends(check_origin)])
async def send_confirmation(request: Request, principal: Principal = Depends(current_user),
                            db: AsyncSession = Depends(get_request_db_session)):
    await limit_mail(db, f'account:{principal.id}')
    await session_principal(db, request.cookies.get(COOKIE), lock_user=True)
    user = await db.get(User, principal.id)
    if user.email is None or user.email_verified:
        raise HTTPException(409, 'There is no email to confirm')
    message = confirmation_message(user.email, await create_link(db, user, CONFIRM, site_origin(request)))
    await db.commit()
    try:
        await send_mail(*message)
    except MailUnavailable:
        raise HTTPException(503, MAIL_UNAVAILABLE) from None
    return success_response({'sent': True})


@router.post('/me/confirm-email', dependencies=[Depends(check_origin)])
async def confirm_own_email(body: EmailLink, principal: Principal = Depends(current_user),
                            db: AsyncSession = Depends(get_request_db_session)):
    return success_response(await confirm_email(db, principal.id, body.token))


@router.post('/password-reset', dependencies=[Depends(check_origin)])
async def request_password_reset(body: PasswordResetRequest, request: Request, background: BackgroundTasks,
                                 db: AsyncSession = Depends(get_request_db_session)):
    if not mail_configured():
        raise HTTPException(503, MAIL_UNAVAILABLE)
    await limit_mail(db, f'network:{visitor_network(request)}')
    await limit_mail(db, f'address:{body.email}')
    user = await find_resettable(db, body.email)
    if user is not None:
        username = user.username
        link = await create_link(db, user, RESET, site_origin(request))
        background.add_task(send_in_background, *reset_message(body.email, username, link))
    await db.commit()
    # The same answer for every address does not reveal who has an account.
    return success_response({'requested': True})


@router.post('/password-reset/confirm', dependencies=[Depends(check_origin)])
async def reset_password(body: PasswordReset, db: AsyncSession = Depends(get_request_db_session)):
    await set_password_by_link(db, body.token, body.password)
    return success_response({'changed': True})


@router.post('/me/sign-out-everywhere', dependencies=[Depends(check_origin)])
async def sign_out_everywhere(request: Request, response: Response, principal: Principal = Depends(current_user),
                              db: AsyncSession = Depends(get_request_db_session)):
    # Every account change locks the user first, so this one cannot deadlock with a password reset.
    await session_principal(db, request.cookies.get(COOKIE), lock_user=True)
    await revoke_sessions(db, principal.id)
    await forget_devices(db, principal.id)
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
