# FastAPI interprets Depends defaults as route metadata.
# ruff: noqa: B008
"""The signed-in user's notification settings and the links that turn emails off."""
from typing import Annotated

from dashboard.db.session import get_request_db_session
from dashboard.schemas.notifications import DeviceChoice, EmailChoice
from dashboard.schemas.response import success_response
from dashboard.services.authentication import (
    Principal,
    check_origin,
    current_user,
    limit_mail,
)
from dashboard.services.notifications.choices import (
    choose_device,
    choose_emails,
    forget_devices,
    queue_test,
    read_choices,
    unsubscribe,
)
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter(prefix='/dashboard/notifications', tags=['dashboard'])


async def saved(db: AsyncSession, user: Principal):
    result = await read_choices(db, user.id)
    await db.commit()
    return success_response(result)


@router.get('')
async def notifications(user: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)):
    return success_response(await read_choices(db, user.id))


@router.put('/email', dependencies=[Depends(check_origin)])
async def update_email(body: EmailChoice, user: Principal = Depends(current_user),
                       db: AsyncSession = Depends(get_request_db_session)):
    await choose_emails(db, user, body.kinds)
    return await saved(db, user)


@router.put('/device', dependencies=[Depends(check_origin)])
async def update_device(body: DeviceChoice, user: Principal = Depends(current_user),
                        db: AsyncSession = Depends(get_request_db_session)):
    await choose_device(db, user.id, body)
    return await saved(db, user)


@router.delete('/devices/{device_id}', dependencies=[Depends(check_origin)])
async def remove_device(device_id: int, user: Principal = Depends(current_user),
                        db: AsyncSession = Depends(get_request_db_session)):
    await forget_devices(db, user.id, device_id)
    return await saved(db, user)


@router.post('/test', dependencies=[Depends(check_origin)])
async def send_test(user: Principal = Depends(current_user), db: AsyncSession = Depends(get_request_db_session)):
    await limit_mail(db, f'test:{user.id}')
    queued = await queue_test(db, user)
    await db.commit()
    return success_response({'queued': queued})


# Mail services call this address themselves, without an account or an Origin header (RFC 8058).
# The token can only turn off one type of email.
@router.post('/unsubscribe')
async def turn_off_emails(token: Annotated[str, Query(min_length=1, max_length=64)],
                          db: AsyncSession = Depends(get_request_db_session)):
    kind = await unsubscribe(db, token)
    await db.commit()
    return success_response({'kind': kind})
