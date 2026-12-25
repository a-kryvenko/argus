"""Select nearby forecast points and render the public summary SVGs."""
import logging
import math
from bisect import bisect_right
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import pairwise

from forecast.predictions import PREDICTION_COLUMNS

from prophet.schemas.forecast_release import forecast_csv_reader

logger = logging.getLogger(__name__)


def render_image(before, current, after, critical_levels) -> bytes:
    width, height, padding = 480, 240, 12
    colors = ('#22c55e', '#eab308', '#f97316', '#ef4444', '#dc143c')
    points = [*before, current, *after]
    values = [point['value'] for point in points]
    times = [point['time'] for point in points]
    if not (2 <= len(before) <= 3 and 2 <= len(after) <= 3):
        raise ValueError('Expected two or three points before and after the current observation')
    if any(time.utcoffset() is None for time in times) or any(a >= b for a, b in pairwise(times)):
        raise ValueError('Point times must be aware and strictly increasing')
    if not all(math.isfinite(value) for value in [*values, *critical_levels]):
        raise ValueError('Values and critical levels must be finite')
    if not 1 <= len(critical_levels) <= 4 or not (
        all(a < b for a, b in pairwise(critical_levels)) or
        all(a > b for a, b in pairwise(critical_levels))
    ):
        raise ValueError('Expected one to four ordered critical levels')
    low, high = min(values), max(values)
    margin = (high-low) * .1 if high > low else max(abs(low) * .05, 1.)
    low, high = low-margin, high+margin

    def y(value):
        return height-padding - (value-low)/(high-low)*(height-2*padding)

    coordinates = [(
        padding + index/(len(points)-1)*(width-2*padding),
        y(point['value']),
    ) for index, point in enumerate(points)]
    levels = critical_levels
    direction = 1 if (levels[-1] > levels[0] if len(levels) > 1 else levels[0] >= 0) else -1
    levels = [value*direction for value in levels]
    # Extend the first danger band down to green; a lone level uses zero as its safe baseline.
    safe = levels[0]-(levels[1]-levels[0] if len(levels) > 1 else max(abs(levels[0]), 1.))
    anchors = [(safe, colors[0]),
               *((level, colors[i+1]) for i, level in enumerate(levels))]
    stops = ''.join(f'<stop offset="{(value-safe)/(levels[-1]-safe):.6f}" stop-color="{color}"/>'
                    for value, color in anchors)
    line = ' '.join(f'{x:.3f},{v:.3f}' for x, v in coordinates)
    current_x = coordinates[len(before)][0]
    dots = ''.join(f'<circle cx="{x:.3f}" cy="{v:.3f}" r="{5 if i == len(before) else 3.5}" '
                   'fill="url(#risk)"/>' for i, (x, v) in enumerate(coordinates))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="480" height="240" viewBox="0 0 480 240">'
            f'<defs><linearGradient id="risk" gradientUnits="userSpaceOnUse" x1="0" x2="0" '
            f'y1="{y(safe*direction):.3f}" y2="{y(levels[-1]*direction):.3f}">{stops}'
            '</linearGradient></defs>'
            f'<line x1="{current_x:.3f}" x2="{current_x:.3f}" '
            f'y1="{padding}" y2="{height-padding}" '
            'stroke="white" stroke-width="1.5" vector-effect="non-scaling-stroke" '
            'stroke-dasharray="4 4" stroke-opacity="0.7"/>'
            f'<polyline points="{line}" fill="none" stroke="url(#risk)" stroke-width="2" '
            'vector-effect="non-scaling-stroke" '
            f'stroke-linecap="round" stroke-linejoin="round"/>{dots}</svg>').encode()


def timestamp(value):
    stamp = datetime.fromisoformat(value) if isinstance(value, str) else value
    if stamp.tzinfo is None:
        raise ValueError('Observation and forecast timestamps must include a timezone')
    return stamp.astimezone(UTC)


def interval_value(index, thresholds):
    if index == 0:
        return thresholds[0]-(thresholds[1]-thresholds[0] if len(thresholds) > 1 else 1.)
    if index == len(thresholds):
        return thresholds[-1]+(thresholds[-1]-thresholds[-2] if len(thresholds) > 1 else 1.)
    return (thresholds[index-1]+thresholds[index])/2


def threshold_value(probabilities, thresholds):
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError('Invalid threshold probabilities')
    survival = [1.]
    for probability in probabilities:
        survival.append(min(survival[-1], probability))
    survival.append(0.)
    masses = [a-b for a, b in pairwise(survival)]
    return interval_value(max(range(len(masses)), key=masses.__getitem__), thresholds)


def chart_variable(artifact):
    columns = PREDICTION_COLUMNS.get(artifact.name, ())
    median = next((name for name in columns if name.endswith('_q50')), None)
    prefix = median[:-4] if median else columns[0][2:].rsplit('_ge_', 1)[0] if columns and columns[0].startswith('p_') else None
    if prefix is None:
        return None
    metric = {'f107': 'f10_7', 'bs': 'bz'}.get(prefix, prefix)
    thresholds = {float(name.rsplit('_ge_', 1)[1]): name for name in columns if name.startswith('p_')}
    return metric, median, thresholds, prefix == 'bs'


def _select_artifacts(releases):
    """Choose one artifact per metric, preferring quantiles to probabilities."""
    selected = {}
    for release in releases:
        for artifact in release.artifacts:
            variable = chart_variable(artifact)
            if variable and (variable[0] not in selected or variable[1]):
                selected[variable[0]] = (release, artifact, variable)
    return selected


def _future_points(artifact, variable, now):
    _, median, threshold_columns, southward = variable
    thresholds = sorted(threshold_columns)
    future = {}
    for row in forecast_csv_reader(artifact.csv_text):
        valid = timestamp(row['valid_time'])
        if valid <= now:
            continue
        value = float(row[median]) if median else threshold_value(
            [float(row[threshold_columns[t]]) for t in thresholds], thresholds)
        future[valid] = -value if southward else value
    return future


def _display_value(value, *, thresholds, southward):
    """Show an observation at the same interval midpoint as threshold forecasts."""
    if not thresholds:
        return value
    value = max(-value, 0.) if southward else value
    representative = interval_value(bisect_right(thresholds, value), thresholds)
    return -representative if southward else representative


def _past_points(history, latest, *, cadence, count, tolerance, display):
    values = {point['time']: point['value'] for point in history
              if point['quality'] not in ('missing', 'flagged') and point['time'] < latest['time']}
    before = []
    for step in range(count, 0, -1):
        target = latest['time']-timedelta(hours=cadence*step)
        times = [time for time in values if target-tolerance < time <= target]
        if times:
            time = max(times)
            before.append({'time': time, 'value': display(values[time])})
    return before


def render_charts(releases, current, histories, levels, now):
    images, outlooks = {}, {}
    for metric, (release, artifact, variable) in _select_artifacts(releases).items():
        _, _, threshold_columns, southward = variable
        latest = current.get(metric)
        daily = metric in ('f10_7', 's10', 'm10', 'y10')
        cadence, count = (24, 3) if daily else (3, 2) if metric in ('kp', 'ap') else (1, 3)
        anchor = (release.issue_time if daily else latest['time'] if latest else now).replace(
            minute=0, second=0, microsecond=0)
        first = max(1, int((now-anchor).total_seconds() // (cadence*3600))+1)
        targets = {anchor+timedelta(hours=cadence*step) for step in range(first, first+count)}
        future = _future_points(artifact, variable, now)
        after = {time: value for time, value in future.items() if time in targets}
        outlooks[metric] = list(after.values())
        if not latest or latest['quality'] in ('missing', 'flagged') or metric not in levels:
            continue

        display = partial(_display_value, thresholds=sorted(threshold_columns), southward=southward)
        before = _past_points(histories.get(metric, []), latest, cadence=cadence, count=count,
                              tolerance=timedelta(hours=24 if daily else 1), display=display)
        if len(before) < 2 or len(after) < 2:
            logger.info('Summary chart %s has insufficient history or future points', metric)
            continue
        images[metric] = render_image(
            before, {'time': latest['time'], 'value': display(latest['value'])},
            [{'time': time, 'value': value} for time, value in sorted(after.items())], levels[metric])
    return images, outlooks
