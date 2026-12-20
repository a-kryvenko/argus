"""Forecast-owned history windows over Clio's compact numeric and file resources."""
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from math import isfinite

import httpx
from forecast.inputs import GeomagneticHistory
from forecast.observation import Observation
from forecast.observation_inputs import ObservationInputs, SourceMeasurement

HISTORY_DAYS = 60
DRIVER_HISTORY_DAYS = 35
MEANS = ('f10_7_81mean', 's10_81mean', 'm10_81mean', 'y10_81mean')
WIND = ('bx', 'by', 'bz', 'v', 'n', 't')
MODEL_INPUT_METRICS = (*WIND, 'kp', 'dst', 'ap', 'f10_7')
GEOMAGNETIC_METRICS = ('by', 'bz', 'v', 'n', 'kp', 'dst', 'f10_7')
RECURRENCE_START = timedelta(days=29)


def read_resource(request, url, token, path, **params):
    response = request(url.rstrip('/') + path, params=params, headers={'Authorization': f'Bearer {token}'})
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get('success') is not True or payload.get('data') is None:
        raise ValueError('Observation service returned an unsuccessful response')
    return payload['data']


def clio_timestamp(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError('Clio query timestamps require a timezone')
    return value.astimezone(UTC).isoformat().removesuffix('+00:00') + 'Z'


def read_latest_samples(request: Callable[..., httpx.Response], url: str, token: str,
                        metrics: Iterable[str]) -> dict[str, dict]:
    data = read_resource(request, url, token, '/internal/v1/observations/latest', metrics=','.join(metrics))
    if not isinstance(data, dict) or not isinstance(data.get('samples'), dict):
        raise TypeError('Expected latest observation samples')
    return data['samples']


def read_hourly_history(request: Callable[..., httpx.Response], url: str, token: str,
                        start: datetime, end: datetime, metrics: Iterable[str]) -> list[dict]:
    metrics = tuple(metrics)
    data = read_resource(request, url, token, '/internal/v1/observations/history',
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


def read_normalized_history(client: httpx.Client, url: str, token: str,
                            as_of: datetime) -> tuple[datetime, list[dict]]:
    end = _hour(as_of)
    rows = read_hourly_history(client.get, url, token, end - RECURRENCE_START, end, MODEL_INPUT_METRICS)
    if not rows:
        raise ValueError('No stored normalized hours in the requested history range')
    return datetime.now(UTC), rows


def stored_observations(rows: list[dict]) -> Observation:
    return Observation.model_validate({'points': [
        {'issue_time': row['time'], **{metric: row[metric] for metric in MODEL_INPUT_METRICS}}
        for row in rows if all(row.get(metric) is not None for metric in MODEL_INPUT_METRICS)]})


def normalized_hourly(rows: list[dict]) -> dict:
    return {'resolution_seconds': 3600, 'series': {
        metric: {'points': [{'observed_at': row['time'], 'value': row[metric]}
                            for row in rows if row.get(metric) is not None]}
        for metric in WIND}}


def read_observations(client: httpx.Client, url: str, token: str, as_of: datetime, *,
                       request: Callable[..., httpx.Response] | None = None) -> ObservationInputs:
    read_at = datetime.now(UTC)
    rows = read_hourly_history(request or client.get, url, token,
                               as_of - timedelta(days=HISTORY_DAYS), as_of + timedelta(microseconds=1),
                               MODEL_INPUT_METRICS)
    observations = stored_observations(rows)
    driver_start = as_of - timedelta(days=DRIVER_HISTORY_DAYS)
    indices = [{'metric': metric, 'value': row[metric], 'observed_at': row['time']}
               for row in rows if datetime.fromisoformat(row['time']) >= driver_start
               for metric in ('f10_7', 'dst', 'ap') if row.get(metric) is not None]
    speed = [{'issue_time': row['time'], 'v': row['v']} for row in rows
             if row.get('v') is not None and 0 <= row['v'] < 9999]
    density = [{'issue_time': row['time'], 'n': row['n']} for row in rows
               if row.get('n') is not None and row['n'] >= 0 and row['n'] != 999.9]
    return ObservationInputs(as_of=as_of, read_at=read_at, observations=observations,
        measurements=indices, speed_observations=speed, density_observations=density)


def read_published_means(client: httpx.Client, url: str, token: str) -> list[SourceMeasurement]:
    """Read Clio's latest published solar means."""
    samples = read_latest_samples(client.get, url, token, MEANS)
    means = []
    for metric in MEANS:
        sample = samples.get(metric)
        if not isinstance(sample, dict) or not _usable_value(sample):
            continue
        means.append(SourceMeasurement.model_validate({
            'metric': metric, 'value': sample['value'], 'observed_at': sample['observed_at']}))
    return means


def _usable_value(point):
    value = point.get('value')
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
            and point.get('quality') in (None, '', 'good', 'unverified'))


def _hour(stamp):
    return stamp.astimezone(UTC).replace(minute=0, second=0, microsecond=0)


def _kp_start(stamp):
    hour = _hour(stamp)
    return stamp == hour and hour.hour % 3 == 0


def prepare_geomagnetic_history(rows: list[dict], as_of: datetime) -> GeomagneticHistory:
    """Stamp stored hours at their end and sample Kp on the three-hour recurrence grid."""
    end = _hour(as_of)
    recent_start = end - timedelta(hours=168)
    raw, prior = [], []
    for row in rows:
        start = datetime.fromisoformat(row['time'])
        if start >= end:
            continue
        if row.get('kp') is not None and _kp_start(start):
            raw.append({'time': start, 'kp': row['kp']})
        if start >= recent_start:
            prior.append({'time': start + timedelta(hours=1),
                          **{metric: row.get(metric) for metric in GEOMAGNETIC_METRICS}})
    return GeomagneticHistory(raw=raw, prior=prior)


def apply_solar_measurements(inputs, calibrated):
    inputs.measurements = [row for row in inputs.measurements if row.metric not in ('s10', 'm10', 'y10')] + calibrated
    by_time = {}
    for row in calibrated:
        by_time.setdefault(row.observed_at, {})[row.metric] = row.value
    for point in inputs.observations.points:
        for metric in ('s10', 'm10', 'y10'):
            setattr(point, metric, by_time.get(point.issue_time, {}).get(metric))
