"""Build the public summary, calculate risks and publish SVGs in S3."""
import asyncio
import json
import logging
import math
import os
from datetime import UTC, datetime, timedelta

import httpx
from common.config import get_config
from common.data import datamanager
from forecast.solar_wind_events import SolarWindEventForecast

from prophet.config import load_config
from prophet.schemas.forecast_release import ForecastRelease, forecast_csv_reader
from prophet.services.files import atomic_write
from prophet.services.inputs.clio import (
    clio_client,
    read_hourly_history,
    read_latest_samples,
)
from prophet.services.inputs.observations import WIND
from prophet.services.releases.artifact_objects import ArtifactObjectReadError
from prophet.services.releases.publication import ReleaseNotFound, read_release
from prophet.services.solar_indices import read_solar_indices
from prophet.services.summary_charts import render_charts, timestamp
from prophet.variables import VARIABLE_UNITS

logger = logging.getLogger(__name__)
PREFIX = 'forecasts/summary'
PRODUCTS = ('solar-wind-speed', 'solar-wind-density', 'solar-wind-temperature',
            'geomagnetic-activity', 'dst', 'hmf', 'solar-radiation')


GROUPS = {
    'plasma': ('Plasma', (('v', 'v'), ('n', 'n'), ('t', 't'))),
    'geo': ('Geomagnetic', (('kp', 'Kp'), ('ap', 'Ap'), ('dst', 'Dst'))),
    'hmf': ('HMF', tuple((m, m.capitalize()) for m in ('bt', 'bx', 'by', 'bz'))),
    'radio': ('Radio', (('f10_7', 'F10.7'), ('s10', 'S10'), ('m10', 'M10'), ('y10', 'Y10'))),
}
# The summary is displayed as is, so dimensionless Kp and ap have no unit text.
UNITS = {**VARIABLE_UNITS, 'kp': '', 'ap': ''}


def sample(time, value, now, *, quality=None):
    time = timestamp(time)
    if value is None or not math.isfinite(float(value)) or time > now or quality in ('missing', 'flagged'):
        return None
    return {'time': time, 'value': float(value), 'quality': None}


def read_observations(now):
    """Use Clio's numeric interface without importing public API presentation code."""
    metrics = tuple(metric for _, variables in GROUPS.values() for metric, _ in variables)
    history_metrics = tuple(metric for metric in metrics if metric not in ('s10', 'm10', 'y10'))
    with clio_client(timeout=30, connect=5) as client:
        latest = read_latest_samples(client, metrics)
        try:
            history = read_hourly_history(client, now-timedelta(hours=12), now, history_metrics)
        except (httpx.HTTPError, ValueError, TypeError):
            logger.warning('Summary observation history is unavailable')
            history = []
    current, histories = {}, {}
    for metric in metrics:
        observation = latest.get(metric)
        if isinstance(observation, dict):
            point = sample(observation['observed_at'], observation.get('value'), now,
                           quality=observation.get('quality'))
            if point is not None:
                current[metric] = point
        points = [point for row in history if (metric not in (*WIND, 'bt') or row.get('wind_time_basis') == 'l1')
                  and (point := sample(row['time'], row.get(metric), now)) is not None]
        if points:
            histories[metric] = points
    return current, histories


def risk_level(point, future, levels):
    values = ([point['value']] if point else []) + list(future)
    values = [value for value in values if math.isfinite(value)]
    if not values or not levels:
        return 0
    peak = -min(values) if all(level < 0 for level in levels) else max(map(abs, values))
    return min(4, sum(peak >= abs(level) for level in levels))


def cme_events(events, now, grace_hours=24):
    fields = {'event_id', 'source_url', 'observed_at',
              'arrival_window_start', 'arrival_window_end'}
    cutoff = now-timedelta(days=7)
    return [event.model_dump(mode='json', include=fields) for event in events.events
            if event.kind == 'cme' and cutoff <= (event.observed_at or event.available_at) <= now
            and event.available_at <= now
            and event.status in ('predicted_hit', 'prediction_elapsed')
            and event.arrival_target == 'Earth' and event.arrival_at is not None
            and (event.arrival_window_end or event.arrival_at)+timedelta(hours=grace_hours) >= now] if events else []


async def _read_summary_release(product: str) -> ForecastRelease | None:
    try:
        return await read_release(product)
    except (ReleaseNotFound, ArtifactObjectReadError) as exc:
        logger.warning('Summary forecast is unavailable for %s: %s', product, exc)
        return None


async def read_event_forecast():
    release = await _read_summary_release('solar-wind-events')
    if release is None:
        return None
    row = next(forecast_csv_reader(release.artifacts[0].csv_text))
    return SolarWindEventForecast.model_validate_json(row['report_json'])


async def build_summary():
    config = load_config().summary
    now = datetime.now(UTC)
    (current, histories), solar, events = await asyncio.gather(
        asyncio.to_thread(read_observations, now), read_solar_indices(), read_event_forecast())
    if solar is not None and solar.as_of <= now:
        for measurement in solar.items:
            metric = measurement.metric
            point = sample(measurement.observed_at, measurement.value, now)
            if point is not None:
                histories.setdefault(metric, []).append(point)
                if metric != 'f10_7' and (metric not in current or point['time'] > current[metric]['time']):
                    current[metric] = point
    releases = []
    for product in PRODUCTS:
        if (release := await _read_summary_release(product)) is not None:
            releases.append(release)
    images, outlooks = render_charts(releases, current, histories, config.critical_levels, now)
    groups = {}
    for group, (title, metrics) in GROUPS.items():
        items = []
        for metric, label in metrics:
            point = current.get(metric)
            items.append({'title': label,
                'risk_level': risk_level(point, outlooks.get(metric, []), config.critical_levels.get(metric, [])),
                'value': point['value'] if point else None, 'measurements': UNITS[metric],
                'observed_at': point['time'].isoformat() if point else None, 'image_url': None})
        groups[group] = {'title': title, 'items': items, 'risk_level': max(item['risk_level'] for item in items)}
    return {'generated_at': now.isoformat(), 'observations': groups,
            'cme_events': cme_events(events, now, config.cme_grace_hours),
            'cme_events_available': events is not None}, images


def _put_chart(key: str, content: bytes) -> None:
    # A same-minute rerun replaces the chart at its existing URL.
    datamanager.get_s3_client().put_object(
        Bucket=datamanager.bucket_name('public'), Key=key, Body=content, ContentType='image/svg+xml',
        CacheControl='public, max-age=86400, immutable',
    )


async def publish_summary():
    data, images = await build_summary()
    base = os.environ['S3_PUBLIC_BASE_URL'].rstrip('/')
    version = datetime.now(UTC).strftime('%Y%m%d%H%M')
    links = {}
    for metric, content in images.items():
        key = f'{PREFIX}/images/{metric}-{version}.svg'
        await asyncio.to_thread(_put_chart, key, content)
        links[metric] = base+'/'+key
    for group, (_, metrics) in GROUPS.items():
        for item, (metric, _) in zip(data['observations'][group]['items'], metrics):
            item['image_url'] = links.get(metric)
    atomic_write(get_config().data_root/'prophet/summary/latest.json',
                 json.dumps(data, allow_nan=False).encode())
    logger.info('Published summary with %s charts', len(images))
