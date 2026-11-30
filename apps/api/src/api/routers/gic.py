from common.schemas.response import ApiResponse, success_response
from fastapi import APIRouter, Depends, Request, Response

from api.schemas.gic import GicSnapshot
from api.services.authentication import current_user
from api.services.gic import MagnetometerMonitor

router = APIRouter()


@router.get('/dashboard/risk/gic', tags=['dashboard'], dependencies=[Depends(current_user)],
            response_model=ApiResponse[GicSnapshot])
@router.get('/risk/gic', tags=['risk'], response_model=ApiResponse[GicSnapshot])
async def gic_snapshot(request: Request, response: Response):
    monitor: MagnetometerMonitor = request.app.state.magnetometer_monitor
    response.headers['Cache-Control'] = 'no-store'
    return success_response(await monitor.snapshot())
