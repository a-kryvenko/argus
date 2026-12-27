import asyncio
import logging

from dashboard.db.session import get_db_session
from fastapi import APIRouter, HTTPException
from sqlalchemy import text

router = APIRouter()
logger = logging.getLogger(__name__)
READINESS_QUERY = text('''
    SELECT u.password_hash, u.email, u.email_verified, u.created_at, g.permissions, m.group_name, s.expires_at, a.window, t.email, n.kind, d.kinds
    FROM dashboard_user u, dashboard_group g, dashboard_membership m,
         dashboard_session s, dashboard_login_attempt a, dashboard_email_token t,
         notification_email n, notification_device d
    LIMIT 0
''')


@router.get('/health/live')
async def live():
    return {'service': 'dashboard', 'status': 'ok'}


@router.get('/health/ready')
async def ready():
    try:
        async with asyncio.timeout(5):
            async with get_db_session() as db:
                await db.execute(READINESS_QUERY)
    except Exception as exc:  # noqa: BLE001 - any storage failure means not ready
        logger.warning('Dashboard readiness failed: %s', type(exc).__name__)
        raise HTTPException(503, 'API storage is not ready') from None
    return {'service': 'dashboard', 'status': 'ok'}
