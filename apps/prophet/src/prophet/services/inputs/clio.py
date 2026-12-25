"""Clio HTTP client and its common observation resources."""
import os
from collections.abc import Iterable
from datetime import UTC, datetime

import httpx


def clio_client(*, timeout: float, connect: float = 10) -> httpx.Client:
    url, token = os.getenv('OBSERVATIONS_URL'), os.getenv('OBSERVATIONS_SERVICE_TOKEN')
    if not url or not token:
        raise RuntimeError('OBSERVATIONS_URL and OBSERVATIONS_SERVICE_TOKEN are required')
    return httpx.Client(base_url=url, headers={'Authorization': f'Bearer {token}'},
                        timeout=httpx.Timeout(timeout, connect=connect), follow_redirects=False, trust_env=False)


def read_resource(client: httpx.Client, path: str, **params):
    response = client.get(path, params=params)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get('success') is not True or payload.get('data') is None:
        raise ValueError('Observation service returned an unsuccessful response')
    return payload['data']


def clio_timestamp(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError('Clio query timestamps require a timezone')
    return value.astimezone(UTC).isoformat().removesuffix('+00:00') + 'Z'


def read_latest_samples(client: httpx.Client, metrics: Iterable[str]) -> dict[str, dict]:
    data = read_resource(client, '/internal/v1/observations/latest', metrics=','.join(metrics))
    if not isinstance(data, dict) or not isinstance(data.get('samples'), dict):
        raise TypeError('Expected latest observation samples')
    return data['samples']


def read_hourly_history(client: httpx.Client, start: datetime, end: datetime, metrics: Iterable[str]) -> list[dict]:
    metrics = tuple(metrics)
    data = read_resource(client, '/internal/v1/observations/history',
                         metrics=','.join(metrics), **{'from': clio_timestamp(start), 'to': clio_timestamp(end)})
    if not isinstance(data, dict) or data.get('interval') != '1h' or not isinstance(data.get('points'), list):
        raise ValueError('Expected Clio hourly observation history')
    for point in data['points']:
        if not isinstance(point, dict) or not isinstance(point.get('time'), str):
            raise TypeError('Expected a timestamp for each hourly observation')
        if datetime.fromisoformat(point['time']).utcoffset() is None:
            raise ValueError('Hourly observations require a timezone')
        for metric in metrics:
            value = point.get(metric)
            if value is not None and type(value) not in (int, float):
                raise TypeError(f'Expected a numeric observation for {metric}')
    return data['points']
