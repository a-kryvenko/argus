import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from forecast.inputs import ForecastInputs
from forecast.observation import Observation, ObservationPoint
from prophet.services.inputs import solar_indices as service

NOW = datetime(2026, 9, 29, 12, tzinfo=UTC)
TODAY = NOW.replace(hour=0)


def inputs():
    point = ObservationPoint(issue_time=NOW, bx=1, by=2, bz=-3, v=420, n=5,
                             t=100000, kp=2, dst=-10, ap=5, f10_7=120)
    return ForecastInputs(as_of=NOW, read_at=NOW, observations=Observation(points=[point]))


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    """Each index equals 100 plus its first feature, except Y10, which uses the X-ray background."""
    from forecast_core.data_pipelines.solar_indices import (
        INDEX_FEATURE_COLUMNS,
        SolarIndexCalibration,
    )
    artifact = tmp_path / 'calibration.json'
    used = {name: features[0] for name, features in INDEX_FEATURE_COLUMNS.items()} | {'y10': 'goes_xray_background'}
    calibrations = {name: SolarIndexCalibration(
        feature_columns=features, feature_means=(0.,)*len(features), feature_scales=(1.,)*len(features),
        intercept=100., coefficients=tuple(float(feature == used[name]) for feature in features))
        for name, features in INDEX_FEATURE_COLUMNS.items()}
    artifact.write_text(json.dumps({
        'version': 1,
        'calibrations': {name: asdict(value) for name, value in calibrations.items()},
    }, allow_nan=False))
    monkeypatch.setattr(service, 'get_config', lambda: SimpleNamespace(workdir=tmp_path,
        models_registry={'models': {'solar_index_calibration': {'calibration_path': artifact.name}}}))
    return artifact


def goes_hours():
    """Hourly points as Clio serves them: one background value at the start of each day."""
    from forecast_core.data_pipelines.solar_indices import REQUIRED_GOES_COLUMNS

    backgrounds = {-2: 7., -1: 8., 0: 9.}
    points = []
    for day, background in backgrounds.items():
        for hour in range(24 if day else 13):
            point = dict.fromkeys(REQUIRED_GOES_COLUMNS[1:], 1.)
            del point['goes_euvs_quality_valid']
            at = TODAY + timedelta(days=day, hours=hour)
            points.append(point | {'time': at.isoformat().replace('+00:00', 'Z'),
                                   'goes_xray_background': None if hour else background})
    return points


def test_indices_cover_completed_days_and_the_current_hour(calibration):
    rows = {(row.metric, row.observed_at): row.value for row in service.solar_measurements(goes_hours(), NOW)}
    yesterday = TODAY - timedelta(hours=12)
    # Each day uses the previous day's background; the first day has none and is skipped.
    assert rows == {
        ('s10', yesterday): 101., ('m10', yesterday): 101., ('y10', yesterday): 107.,
        ('s10', NOW): 101., ('m10', NOW): 101., ('y10', NOW): 108.,
    }


def test_daily_median_uses_hourly_means(calibration):
    points = goes_hours()
    for point, value in zip(points[24:48], [1.] * 11 + [2.] * 11 + [50.] * 2, strict=True):
        point['goes_mgii_index'] = value
    points[30]['goes_mgii_index'] = None
    rows = {(row.metric, row.observed_at): row.value for row in service.solar_measurements(points, NOW)}
    assert rows['m10', TODAY - timedelta(hours=12)] == 102.


def test_missing_last_hour_withholds_the_current_estimate(calibration):
    points = [point for point in goes_hours() if point['time'] < '2026-09-29T11']
    assert {row.observed_at for row in service.solar_measurements(points, NOW)} == {TODAY - timedelta(hours=12)}


def test_missing_calibration_or_history_keeps_estimates_absent(calibration):
    assert service.solar_measurements([], NOW) == []
    calibration.unlink()
    assert service.solar_measurements(goes_hours(), NOW) == []


async def test_legacy_snapshot_drops_gong_features_before_storage(monkeypatch):
    from contextlib import nullcontext

    from prophet.services.releases import recording as runs
    payload = inputs().model_dump(mode='json')
    payload['gong'] = {'feature_version': 'gong-bands-v1', 'features': {'b_lat_old': 10.}}
    parsed = ForecastInputs.model_validate_json(json.dumps(payload))
    connection = Mock(execute=AsyncMock(return_value=Mock(rowcount=1)))
    connection.execute.return_value.rowcount = 1
    monkeypatch.setattr(runs, 'transaction', lambda _: nullcontext(connection))
    await runs.RunRecorder('test-run', object(), product='dst').snapshot(parsed)
    stored = connection.execute.call_args.args[1]
    assert 'gong' not in stored['payload']
    assert 'gong' not in stored['input_diagnostics']
    assert stored['payload']['observations'] == payload['observations']


pytestmark = pytest.mark.anyio
