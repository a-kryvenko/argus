"""Minute wind and geomagnetic observations for rapid L1 forecasts."""
from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd

from prophet.services.inputs.observations import _kp_start, _usable_value, read_hourly_history, read_resource

MINUTE = timedelta(minutes=1)
WIND_HISTORY = timedelta(hours=4)
INDEX_HISTORY = timedelta(hours=18)
WIND_PRODUCTS = {
    'v': 'swpc.rtsw_plasma', 'n': 'swpc.rtsw_plasma',
    'bx': 'swpc.rtsw_mag', 'by': 'swpc.rtsw_mag', 'bz': 'swpc.rtsw_mag', 'bt': 'swpc.rtsw_mag',
}
STANDALONE_WIND = {
    'v': ('plasma_speed', 'plasma_received_at'),
    'n': ('plasma_density', 'plasma_density_received_at'),
    'bt': ('mag_bt', 'mag_bt_received_at'),
    'bz': ('mag_bz', 'mag_bz_received_at'),
}
INDEXES = {
    'kp': (10800, timedelta(hours=4)),
    'dst': (3600, timedelta(hours=2)),
}


def read_operational_wind(client: httpx.Client, url: str, token: str, as_of: datetime) -> pd.DataFrame:
    """Fetch four hours of closed minute measurements from Clio."""
    # Clio measures age from request time, including the current partial minute.
    payload = read_resource(client.get, url, token, '/internal/v1/observations/operational',
                            metrics=','.join(WIND_PRODUCTS), max_age_minutes=WIND_HISTORY // MINUTE + 1)
    return prepare_l1_wind_history(payload, as_of)


def read_normalized_indices(client: httpx.Client, url: str, token: str,
                            as_of: datetime) -> tuple[pd.Series, pd.Series]:
    """Read normalized values at the interval starts used by the forecast."""
    end = _cutoff(as_of)
    start = end - INDEX_HISTORY
    rows = read_hourly_history(client.get, url, token, start, end, INDEXES)
    values: dict[str, dict[datetime, float]] = {metric: {} for metric in INDEXES}
    for row in rows:
        at = _utc(row.get('time'))
        if at is None or not start <= at < end or at.minute or at.second or at.microsecond:
            continue
        if row.get('kp') is not None and _kp_start(at):
            values['kp'][at] = row['kp']
        if row.get('dst') is not None:
            values['dst'][at] = row['dst']
    return _index_series(values['kp'], 'kp'), _index_series(values['dst'], 'dst')


def _index_series(values: dict[datetime, float], metric: str) -> pd.Series:
    clock = pd.DatetimeIndex(values.keys(), tz='UTC', name='time')
    return pd.Series(list(values.values()), index=clock, dtype=float, name=metric).sort_index()


def _utc(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo is not None else None


def _cutoff(as_of):
    if as_of.utcoffset() is None:
        raise ValueError('Expected a timezone-aware observation cutoff')
    return as_of.astimezone(UTC)


def _contract(payload, metric, basis, seconds):
    series = payload.get(metric, {})
    if (series.get('time_basis'), series.get('aggregation'), series.get('resolution_seconds')) != (
        basis, 'source', seconds,
    ):
        raise ValueError(f'Expected native Clio series for {metric}')
    return series['points']


def _known_points(points, start, cutoff, delay):
    for point in points:
        if not isinstance(point, dict) or not _usable_value(point):
            continue
        at = _utc(point.get('observed_at'))
        receipt = _utc(point.get('received_at'))
        if at is not None and receipt is not None and start <= at <= receipt <= cutoff and at + delay <= cutoff:
            yield at, receipt, point


def _usable_wind(metric, value):
    if metric == 'v':
        return 100 <= value <= 2500
    if metric == 'n':
        return 0 < value <= 150
    if metric == 'bt':
        return 0 <= value < 400
    return abs(value) < 400


def _usable_index(metric, start, value):
    if metric == 'kp':
        return _kp_start(start) and 0 <= value <= 9
    return not (start.minute or start.second or start.microsecond) and -2000 <= value <= 1000


def prepare_l1_wind_history(payload: dict, as_of: datetime) -> pd.DataFrame:
    """Keep closed L1 vectors plus standalone samples for the rapid forecasts."""
    cutoff = _cutoff(as_of)
    end = cutoff.replace(second=0, microsecond=0)
    start = end - WIND_HISTORY
    clock = pd.date_range(start, end, inclusive='left', freq='min', name='l1_time')
    rows = []
    for metric, product in WIND_PRODUCTS.items():
        points = _contract(payload, metric, 'measurement', 60)
        for at, receipt, point in _known_points(points, start, cutoff, MINUTE):
            spacecraft = point.get('spacecraft')
            value = point['value']
            # Hourly archive rows can share a timestamp with a native L1 sample.
            if (at.second or at.microsecond or point.get('source_product') != product
                    or not isinstance(spacecraft, str) or not spacecraft.strip() or not _usable_wind(metric, value)):
                continue
            rows.append((at, metric, float(value), spacecraft.strip().casefold(), receipt))
    samples = pd.DataFrame(rows, columns=['l1_time', 'metric', 'value', 'spacecraft', 'received_at'])
    samples['l1_time'] = pd.to_datetime(samples.l1_time, utc=True)
    samples['received_at'] = pd.to_datetime(samples.received_at, utc=True)
    grouped = samples.groupby('l1_time')
    values = samples.pivot(index='l1_time', columns='metric', values='value')
    wind = values.reindex(index=clock, columns=list(WIND_PRODUCTS)).astype(float)
    coherent = wind.notna().all(axis=1) & grouped.spacecraft.nunique().reindex(clock, fill_value=0).eq(1)
    wind = wind.where(coherent, axis=0).rename_axis(columns=None)
    wind['received_at'] = grouped.received_at.max().reindex(clock).where(coherent)
    wind['spacecraft'] = grouped.spacecraft.first().reindex(clock).where(coherent)
    for metric, (value, receipt) in STANDALONE_WIND.items():
        native = samples.loc[samples.metric.eq(metric)].set_index('l1_time').reindex(clock)
        wind[value] = native['value'].astype(float)
        wind[receipt] = native['received_at']
        wind[f'{value}_spacecraft'] = native['spacecraft']
    return wind


def prepare_l1_geomagnetic_indices(payload: dict, as_of: datetime) -> tuple[pd.Series, pd.Series]:
    """Keep received Kp and Dst at the interval starts used by training."""
    cutoff = _cutoff(as_of)
    start = cutoff - INDEX_HISTORY
    history = {}
    for metric, (seconds, delay) in INDEXES.items():
        points = _contract(payload, metric, 'source_interval_start', seconds)
        known = {
            at: point['value'] for at, _, point in _known_points(points, start, cutoff, delay)
            if _usable_index(metric, at, point['value'])
        }
        history[metric] = _index_series(known, metric)
    return history['kp'], history['dst']
