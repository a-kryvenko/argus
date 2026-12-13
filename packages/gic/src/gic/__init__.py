"""Reference-line current and probability of exceeding a current threshold."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import fsum, isfinite, pi, sqrt

NEWPORT_CODE = 'NEW'
USGS_BASE = 'https://geomag.usgs.gov'
USGS_LICENSE = 'Public domain'
USGS_LICENSE_URL = 'https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits'

REFERENCE_LENGTH_KM = 100.0
REFERENCE_BEARING_DEG = 90.0
REFERENCE_LOOP_RESISTANCE_OHM = 5.0
# Assumed uniform conductivity for the illustrative corridor, in S/m.
REFERENCE_RESISTIVITY_OHM_M = 1 / 0.031
REFERENCE_HISTORY_MINUTES = 360
MINUTE = timedelta(minutes=1)
STANDARD_FRESHNESS = timedelta(minutes=10)
_MU_0 = 4 * pi * 1e-7
_HALF_SPACE_SCALE = 2e-6 * sqrt(REFERENCE_RESISTIVITY_OHM_M / (pi * _MU_0 * MINUTE.total_seconds()))
HALF_SPACE_WEIGHTS = tuple(
    _HALF_SPACE_SCALE * (sqrt(lag + 1) - sqrt(lag)) for lag in range(REFERENCE_HISTORY_MINUTES)
)

WINDOW = timedelta(hours=3)
WINDOW_COUNT = 8


type HorizontalField = tuple[float, float]
type FieldMinutes = dict[datetime, HorizontalField]


def horizontal_field(x: str, y: str) -> HorizontalField | None:
    north, east = float(x), float(y)
    # Horizontal components are well below the IAGA-2002 sentinels 88888 and 99999 nT.
    if abs(north) < 88888 and abs(east) < 88888:
        return north, east
    return None


@dataclass(frozen=True)
class ReferenceField:
    time: datetime
    eastward_v_per_km: float


def reference_fields(minutes: FieldMinutes) -> list[ReferenceField]:
    """Convolve northward B increments with the uniform half-space step response."""
    changes: deque[float] = deque(maxlen=REFERENCE_HISTORY_MINUTES)
    fields = []
    previous = None
    for time, (north, _) in sorted(minutes.items()):
        if previous and time - previous[0] == MINUTE:
            changes.append(north - previous[1])
        else:
            changes.clear()
        if len(changes) == REFERENCE_HISTORY_MINUTES:
            # Analytically integrate the 1/sqrt(t) kernel over each constant-rate minute.
            eastward = -fsum(weight * change for weight, change in zip(HALF_SPACE_WEIGHTS, reversed(changes), strict=True))
            fields.append(ReferenceField(time, eastward))
        previous = (time, north)
    return fields


def current_amperes(field: ReferenceField) -> float:
    current = abs(field.eastward_v_per_km) * (REFERENCE_LENGTH_KM / REFERENCE_LOOP_RESISTANCE_OHM)
    return round(current, 4)


def current_risk(tails: list[float], exceedance_rates: list[float]) -> float | None:
    """Mix current-exceedance rates over mutually exclusive Kp bands."""
    upper = 1.0
    risk = 0.0
    for probability, rate in zip(tails, exceedance_rates[:-1], strict=True):
        if not isfinite(probability) or not 0 <= probability <= upper:
            return None
        risk += (upper - probability) * rate
        upper = probability
    return risk + upper * exceedance_rates[-1]


def kp_tails(point: dict, cutoffs: list[int]) -> list[float] | None:
    options = (point['variables'].get('kp') or {}).get('binary') or []
    tails = {item['threshold']: item['probability'] for item in options
             if item.get('operator', 'gte') == 'gte'}
    if all(isinstance(tails.get(cutoff), (int, float)) for cutoff in cutoffs):
        return [tails[cutoff] for cutoff in cutoffs]
    return None


def window_start(time: datetime) -> datetime:
    return time.replace(hour=time.hour // 3 * 3, minute=0, second=0, microsecond=0)


def outlook_points(
    now: datetime, forecast: dict | None, *, include_in_progress: bool = True,
) -> list[tuple[datetime, dict | None]]:
    """Use exact native UTC starts for upcoming windows and the closest hour for the active window."""
    active = window_start(now)
    first = active + WINDOW if active < now else active
    points = {}
    if (forecast and forecast['target'] == 'geomagnetic-activity'
            and datetime.fromisoformat(forecast['issue_time']) <= now):
        for point in forecast['predictions']:
            points[datetime.fromisoformat(point['valid_time'])] = point
    starts = [first + step * WINDOW for step in range(WINDOW_COUNT)]
    rows = [(start, points.get(start)) for start in starts]
    if not include_in_progress:
        return rows

    # A release at or after the bin start may only have later hours in this bin.
    # Prefer the nearest valid hour at or after now, then the last earlier hour.
    active_hours = sorted(time for time in points if active <= time < active + WINDOW)
    hour = next((time for time in active_hours if time >= now), active_hours[-1] if active_hours else None)
    if active < first:
        rows.insert(0, (active, points.get(hour)))
    elif rows[0][1] is None:
        rows[0] = (active, points.get(hour))
    return rows


def risk_by_threshold(point: dict | None, model: dict) -> list[float | None]:
    rates = model['exceedance_by_kp_band']
    tails = kp_tails(point, model['kp_cutoffs']) if point else None
    return [current_risk(tails, list(column)) if tails is not None else None
            for column in zip(*rates, strict=True)]


def outlook(now: datetime, forecast: dict | None, model: dict) -> dict:
    threshold = model['default_threshold_a']
    column = model['current_thresholds_a'].index(threshold)
    rows = [{'start': start.isoformat(), 'end': (start + WINDOW).isoformat(),
             'probability': risk_by_threshold(point, model)[column]}
            for start, point in outlook_points(now, forecast)]
    available = [row for row in rows if row['probability'] is not None]
    status = 'available' if len(available) == len(rows) else 'partial' if available else 'unavailable'
    return {'status': status, 'thresholdA': threshold, 'rows': rows,
            'issuedAt': forecast['issue_time'] if available else None,
            'peak': max(available, key=lambda row: row['probability'], default=None)}
