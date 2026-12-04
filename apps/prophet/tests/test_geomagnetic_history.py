from datetime import UTC, datetime, timedelta

from forecast.inputs import GeomagneticHistory
from prophet.services.inputs.observations import prepare_geomagnetic_history


def test_geomagnetic_history_uses_stored_hours_and_preserves_fractional_indices():
    issue = datetime(2026, 11, 26, 12, tzinfo=UTC)
    as_of = issue + timedelta(minutes=8)
    history_time = issue - timedelta(days=27)

    rows = [
        dict(time=history_time.isoformat(), kp=3.67),
        dict(time=(history_time + timedelta(hours=1)).isoformat(), kp=4.33),
        dict(time=(issue - timedelta(hours=3)).isoformat(), kp=4.67),
        dict(time=(issue - timedelta(hours=1)).isoformat(), kp=5.33, dst=-11.5, f10_7=113.7,
             n=2.5, v=350, by=12., bz=-5., wind_time_basis='near_earth'),
        dict(time=issue.isoformat(), kp=7., n=100),
    ]
    result = prepare_geomagnetic_history(rows, as_of)

    assert [(point.time, point.kp) for point in result.raw] == [(history_time, 3.67), (issue-timedelta(hours=3), 4.67)]
    prior = {row.time: row for row in result.prior}
    assert prior[issue].model_dump(exclude_none=True) == {
        'time': issue, 'kp': 5.33, 'dst': -11.5, 'f10_7': 113.7, 'n': 2.5, 'v': 350, 'by': 12., 'bz': -5.}
    assert issue - timedelta(hours=1) not in prior
    assert max(prior) == issue
    assert GeomagneticHistory.model_validate_json(result.model_dump_json()) == result
