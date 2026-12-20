"""Load the GIC screening table and project Prophet's public Kp release."""
import json
import os
from functools import lru_cache

import httpx
from common.config import get_config

from dashboard.services.upstream import UpstreamUnavailable, read_response


@lru_cache(maxsize=1)
def reference_risk_model() -> dict:
    path = get_config().workdir / 'configs/models/gic-reference-line-v1.json'
    return json.loads(path.read_bytes())


async def kp_release(client: httpx.AsyncClient) -> dict | None:
    url, token = os.getenv('FORECASTS_URL'), os.getenv('FORECASTS_SERVICE_TOKEN')
    if not url or not token:
        return None
    try:
        response = await read_response(
            client, 'GET', url, '/internal/v1/public-forecasts/geomagnetic-activity', token,
            deadline=5, max_bytes=1024 * 1024, accepted=(200,),
        )
        return response.json() if response.status_code == 200 else None
    except (UpstreamUnavailable, ValueError):
        return None
