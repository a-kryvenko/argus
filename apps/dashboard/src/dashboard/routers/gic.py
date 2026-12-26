import asyncio

from dashboard.schemas.gic import GicOutlook, GicSnapshot
from dashboard.schemas.response import ApiResponse, success_response
from dashboard.services.authentication import GIC_RISK, require
from dashboard.services.gic import MagnetometerMonitor
from dashboard.services.gic_outlook import kp_release, reference_risk_model
from dashboard.services.upstream import MonitoringClient
from fastapi import APIRouter, Depends, Request, Response
from gic import outlook

router = APIRouter()


@router.get('/dashboard/risk/gic', tags=['dashboard'], dependencies=[Depends(require(GIC_RISK))],
            response_model=ApiResponse[GicSnapshot])
@router.get('/risk/gic', tags=['risk'], response_model=ApiResponse[GicSnapshot])
async def gic_snapshot(request: Request, response: Response, client: MonitoringClient):
    monitor: MagnetometerMonitor = request.app.state.magnetometer_monitor
    response.headers['Cache-Control'] = 'no-store'
    snapshot, forecast = await asyncio.gather(monitor.snapshot(), kp_release(client))
    model = reference_risk_model()
    try:
        result = GicOutlook.model_validate(outlook(snapshot.generated_at, forecast, model))
    except (AttributeError, KeyError, TypeError, ValueError):
        result = GicOutlook.model_validate(outlook(snapshot.generated_at, None, model))
    return success_response(snapshot.model_copy(update={'outlook': result}))
