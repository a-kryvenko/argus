"""Read current observations and published forecasts for the notification rules."""
import asyncio
import csv
import io
import json
import logging
import math
from collections.abc import Callable, Coroutine

import httpx

from dashboard.services.notifications.rules import Arrival, Chances, Conditions, Series
from dashboard.services.project_status import clio_data, read_status, timestamp
from dashboard.services.upstream import UpstreamUnavailable

logger = logging.getLogger(__name__)
# The events forecast is one JSON report inside a CSV cell, beyond the default limit of 128 KB.
csv.field_size_limit(1024 * 1024)


def _time(value: object):
    time = timestamp(value)
    if time is None:
        raise ValueError('Invalid timestamp')
    return time


def _series(data: dict, metric: str) -> Series:
    return [(_time(point['observed_at']), float(point['value'])) for point in data[metric]['points']
            if point.get('value') is not None and point.get('quality') in (None, '')]


def _rows(release: dict, artifact: str) -> list[dict[str, str]]:
    text = next(item['csv_text'] for item in release['artifacts'] if item['name'] == artifact)
    return list(csv.DictReader(io.StringIO(text)))


def _chances(release: dict, artifact: str, column: str) -> Chances:
    values = [(_time(row['valid_time']), float(row[column])) for row in _rows(release, artifact)]
    if not all(math.isfinite(chance) for _, chance in values):
        raise ValueError('Invalid probability')
    return Chances(_time(release['issue_time']), values)


def _arrivals(release: dict) -> list[Arrival]:
    """CMEs predicted to hit Earth directly. Glancing blows arrive too rarely to announce.

    The age of the release does not matter: a predicted arrival stays the best estimate until it changes.
    """
    report = json.loads(_rows(release, 'solar_wind_events')[0]['report_json'])
    return [Arrival(event['event_id'], _time(event['arrival_at'])) for event in report['events']
            if event['kind'] == 'cme' and event['status'] == 'predicted_hit' and event['arrival_target'] == 'Earth'
            and event['arrival_at'] and event['glancing_blow'] is False]


async def _read[T](name: str, request: Coroutine, parse: Callable[..., T]) -> T | None:
    try:
        return parse(await request)
    except (UpstreamUnavailable, ValueError, LookupError, TypeError, AttributeError, StopIteration, csv.Error) as exc:
        # One missing source must not stop the checks that do not need it.
        logger.warning('Notification input %s is unavailable: %s', name, type(exc).__name__)
        return None


async def read_conditions(client: httpx.AsyncClient) -> Conditions:
    def forecast(product: str):
        return read_status(client, f'/internal/v1/forecasts/{product}/latest', 'FORECASTS_URL', 'FORECASTS_SERVICE_TOKEN')

    observations = clio_data(client, '/internal/v1/observations/operational', {'metrics': 'kp,v', 'max_age_minutes': '90'})
    measured, storm, fast_storm, fast_wind, arrivals = await asyncio.gather(
        _read('observations', observations, lambda data: (_series(data, 'kp'), _series(data, 'v'))),
        _read('Kp forecast', forecast('geomagnetic-activity'), lambda data: _chances(data, 'kp_threshold', 'p_kp_ge_5')),
        _read('fast Kp forecast', forecast('geomagnetic-fast-l1'), lambda data: _chances(data, 'kp_ap_fast_l1', 'p_kp_ge_5')),
        _read('wind forecast', forecast('solar-wind-speed'), lambda data: _chances(data, 'plasma_speed_threshold', 'p_v_ge_600')),
        _read('CME forecast', forecast('solar-wind-events'), _arrivals),
    )
    kp, speed = measured or (None, None)
    return Conditions(kp=kp, speed=speed, storm=storm, fast_storm=fast_storm, fast_wind=fast_wind, arrivals=arrivals)
