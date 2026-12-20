"""Read current observation and forecast status directly from their owners."""
import asyncio
import math
import os
from datetime import UTC, datetime, timedelta

import httpx
from common.config import get_config

from dashboard.services.upstream import UpstreamUnavailable, read_response


async def read_status(client: httpx.AsyncClient, path: str, url_env: str, token_env: str,
                      *, params: dict[str, str] | None = None):
    url, token = os.getenv(url_env), os.getenv(token_env)
    if not url or not token:
        raise UpstreamUnavailable
    response = await read_response(
        client, 'GET', url, path, token, deadline=5, max_bytes=1024 * 1024, accepted=(200,), params=params,
    )
    if response.status_code != 200:
        raise UpstreamUnavailable
    return response.json()


def timestamp(value):
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo is not None:
                return stamp.astimezone(UTC)
        except (ValueError, OverflowError):
            pass
    return None


def status_from_observations(observations, *, now=None):
    now = now or datetime.now(UTC)
    policies = get_config().project_config['dashboard']['observations']
    measurements = []
    for metric, policy in policies.items():
        item = observations.get(metric)
        if not isinstance(item, dict):
            item = {}
        observed_at = timestamp(item.get('observed_at'))
        received = timestamp(item.get('received_at'))
        interval = policy.get('interval_minutes', 0) * 60
        age = max(0, (now - observed_at).total_seconds() - interval) if observed_at is not None else None
        threshold = policy['freshness_minutes'] * 60
        state = ('unavailable' if observed_at is None or item.get('usable') is not True else
                 'future' if observed_at > now + timedelta(minutes=5) else 'delayed' if age > threshold else 'fresh')
        measurements.append({'metric': metric, 'latest_observation_at': observed_at, 'received_at': received,
                                 'age_seconds': age, 'stale_after_seconds': threshold, 'status': state})
    return {'generated_at': now, 'status': 'ok' if measurements and all(row['status'] == 'fresh' for row in measurements) else 'degraded',
                'measurements': measurements}


async def _clio_data(client: httpx.AsyncClient, path: str, params: dict[str, str] | None = None) -> object:
    payload = await read_status(client, path, 'OBSERVATIONS_URL', 'OBSERVATIONS_SERVICE_TOKEN', params=params)
    if not isinstance(payload, dict) or payload.get('success') is not True:
        raise ValueError('Invalid Clio response')
    return payload.get('data')


async def _numeric_observations(client: httpx.AsyncClient) -> dict[str, dict]:
    data = await _clio_data(client, '/internal/v1/observations/latest')
    if not isinstance(data, dict) or not isinstance(data.get('samples'), dict):
        raise ValueError('Invalid observation samples')  # noqa: TRY004 - invalid upstream payload
    observations = {}
    for metric, item in data['samples'].items():
        if not isinstance(item, dict):
            continue
        value = item.get('value')
        numeric = type(value) is int or (type(value) is float and math.isfinite(value))
        observations[metric] = {'observed_at': item.get('observed_at'), 'received_at': item.get('received_at'),
                                    'usable': numeric and item.get('quality') in (None, '')}
    return observations


async def _file_observations(client: httpx.AsyncClient, metrics: list[str]) -> dict[str, dict]:
    data = await _clio_data(client, '/internal/v1/files', {'observation': ','.join(metrics)})
    if not isinstance(data, list):
        raise ValueError('Invalid observation files')  # noqa: TRY004 - invalid upstream payload
    observations = {}
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get('file'), dict):
            continue
        metric = item.get('observation')
        if metric not in metrics:
            continue
        observed_at = item.get('source_updated_at' if metric.endswith('_browse') else 'observed_at')
        observations[metric] = {'observed_at': observed_at, 'received_at': item['file'].get('timestamp'), 'usable': True}
    return observations


async def observation_status(client: httpx.AsyncClient) -> dict:
    try:
        policies = get_config().project_config['dashboard']['observations']
        files = [metric for metric, policy in policies.items() if policy.get('kind') == 'file']
        reads = []
        if len(files) < len(policies):
            reads.append(_numeric_observations(client))
        if files:
            reads.append(_file_observations(client, files))
        observations = {}
        sources_read = 0
        for result in await asyncio.gather(*reads, return_exceptions=True):
            if isinstance(result, (UpstreamUnavailable, ValueError)):
                continue
            if isinstance(result, BaseException):
                raise result
            observations.update(result)
            sources_read += 1
        if reads and sources_read == 0:
            raise UpstreamUnavailable
        return status_from_observations(observations)
    except (UpstreamUnavailable, ValueError, KeyError, TypeError, AttributeError):
        return {'status': 'unknown', 'measurements': [], 'error': 'Observation diagnostics unavailable'}


def diagnostic_time(value: str) -> str:
    stamp = timestamp(value)
    if stamp is None:
        raise ValueError('Invalid diagnostic timestamp')
    return stamp.isoformat().replace('+00:00', 'Z')


def _latest_attempt(attempt: dict | None) -> dict | None:
    if attempt is None:
        return None
    status = attempt['status']
    if status not in {'running', 'succeeded', 'partial', 'failed', 'interrupted'}:
        raise ValueError('Unknown attempt status')
    return {
        'status': status,
        'started_at': diagnostic_time(attempt['started_at']),
        'finished_at': diagnostic_time(attempt['finished_at']) if attempt.get('finished_at') else None,
        'error': 'Generation failed; see service logs' if attempt.get('error') else None,
    }


def forecast_diagnostic(item: dict) -> dict:
    freshness = item['freshness']
    if freshness not in {'unavailable', 'future_issue_time', 'unconfigured', 'stale', 'within_age_limit'}:
        raise ValueError('Unknown freshness')
    release = item['current_release']
    current = None
    if release is not None:
        current = {
            'issue_time': diagnostic_time(release['issue_time']),
            'published_at': diagnostic_time(release['published_at']),
        }
    latest = _latest_attempt(item['latest_attempt'])
    failed = latest and latest['status'] in {'failed', 'partial', 'interrupted'}
    healthy = current is not None and freshness == 'within_age_limit' and not failed
    return {
        'product': item['product'], 'freshness': freshness,
        'current_release': current, 'latest_attempt': latest,
        'status': 'ok' if healthy else 'warning',
    }


def forecast_diagnostics(payload: dict) -> list[dict]:
    if not isinstance(payload, dict) or payload.get('contract_version', 1) != 1 or not isinstance(payload.get('products'), list):
        raise ValueError('Invalid forecast diagnostics')
    statuses = {}
    for item in payload['products']:
        product = item.get('product') if isinstance(item, dict) else None
        if not isinstance(product, str) or not product:
            raise ValueError('Missing forecast product')
        try:
            if product in statuses:
                raise ValueError('Duplicate forecast product')
            statuses[product] = forecast_diagnostic(item)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            statuses[product] = {
                'product': product, 'status': 'unknown', 'freshness': 'unavailable',
                'current_release': None, 'latest_attempt': None,
                'error': 'Forecast diagnostics unavailable',
            }
    return list(statuses.values())


async def forecast_status(client: httpx.AsyncClient) -> list[dict] | None:
    try:
        payload = await read_status(client, '/internal/v1/forecasts/status', 'FORECASTS_URL', 'FORECASTS_SERVICE_TOKEN')
        return forecast_diagnostics(payload)
    except (UpstreamUnavailable, ValueError):
        return None


async def read_project_status(client: httpx.AsyncClient) -> dict:
    observations, forecasts = await asyncio.gather(observation_status(client), forecast_status(client))
    healthy = (observations['status'] == 'ok' and forecasts is not None
               and all(item['status'] == 'ok' for item in forecasts))
    result = {
        'status': 'ok' if healthy else 'degraded',
        'observations': observations, 'forecasts': forecasts or [],
        'checked_at': datetime.now(UTC), 'stale': False,
    }
    if forecasts is None:
        result['forecast_error'] = 'Forecast diagnostics unavailable'
    return result
