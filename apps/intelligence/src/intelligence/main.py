"""Authenticated on-demand impact calculations; no forecast generation."""
import asyncio
import os
import secrets
from contextlib import asynccontextmanager, suppress
from typing import Annotated

from common.config import load_project_config
from common.db.session import dispose_engine
from common.schemas.leo_drag import LeoDragAssessment, LeoDragRequest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import text

from intelligence.db.session import get_db_session
from intelligence.density_routes import router as density_router
from intelligence.drag import (
    DragDomainError,
    DragNotReadyError,
    assess_drag,
    refresh_drag_density,
)
from intelligence.monitor_routes import router as monitor_router
from intelligence.public_drag import PublicLeoDragAssessment


async def _refresh_density_cache():
    while True:
        with suppress(DragNotReadyError):
            await asyncio.to_thread(refresh_drag_density)
        await asyncio.sleep(60)


@asynccontextmanager
async def lifespan(_):
    load_project_config()
    refresh = None
    if os.getenv('FORECASTS_URL') and os.getenv('FORECASTS_SERVICE_TOKEN'):
        refresh = asyncio.create_task(_refresh_density_cache())
    try:
        yield
    finally:
        if refresh is not None:
            refresh.cancel()
            with suppress(asyncio.CancelledError):
                await refresh
        await dispose_engine()


app = FastAPI(title='Intelligence impact service', version='1', lifespan=lifespan)
security = HTTPBearer(auto_error=False)


def require_service_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)]):
    expected = os.getenv('INTELLIGENCE_SERVICE_TOKEN')
    if not expected:
        raise HTTPException(503, 'Impact service is not configured')
    if credentials is None or not secrets.compare_digest(credentials.credentials.encode(), expected.encode()):
        raise HTTPException(401, 'Invalid service credentials')


app.include_router(monitor_router, dependencies=[Depends(require_service_token)])
app.include_router(density_router, dependencies=[Depends(require_service_token)])


def calculate_leo_drag(request: LeoDragRequest) -> LeoDragAssessment:
    try:
        return assess_drag(request)
    except DragNotReadyError:
        raise HTTPException(503, 'Atmospheric density or impact backend is not ready') from None
    except DragDomainError as exc:
        raise HTTPException(422, str(exc)) from None


@app.post('/internal/v1/risks/leo-drag', response_model=LeoDragAssessment,
          dependencies=[Depends(require_service_token)])
def leo_drag(request: LeoDragRequest):
    return calculate_leo_drag(request)


@app.post('/internal/v1/public-risks/leo-drag', response_model=PublicLeoDragAssessment,
          dependencies=[Depends(require_service_token)])
def public_leo_drag(request: LeoDragRequest):
    return PublicLeoDragAssessment.from_assessment(calculate_leo_drag(request))


@app.get('/health/live')
def live():
    return {'service': 'intelligence', 'status': 'ok'}


@app.get('/health/ready')
async def ready():
    if not all(os.getenv(key) for key in ('INTELLIGENCE_SERVICE_TOKEN', 'FORECASTS_URL', 'FORECASTS_SERVICE_TOKEN')):
        raise HTTPException(503, 'Impact service is not configured')
    try:
        # Verify the full backend interface before reporting readiness.
        from intelligence_core.api import (  # noqa: F401
            assess_density,
            assess_density_exposure,
            describe_mode,
            evaluate_advisory_events,
            evaluate_drag_events,
            prepare_operator_chart,
            prioritize_monitors,
            reuse_density_advisory,
            summarize_density_advisory,
            summarize_monitor,
        )
    except ImportError:
        raise HTTPException(503, 'Impact backend is not installed') from None
    try:
        async with get_db_session() as session:
            await session.execute(text('SET LOCAL statement_timeout=3000'))
            await session.execute(text('SELECT id FROM drag_profile LIMIT 1'))
    except Exception:  # noqa: BLE001 - readiness reports storage failures without exception details.
        raise HTTPException(503, 'Impact storage is not ready') from None
    return {'service': 'intelligence', 'status': 'ok', 'density_readiness': 'checked_per_request'}
