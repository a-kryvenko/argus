from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from clio.ingestion.utils.slots import slots


def test_slots_align_and_include_only_instants_in_the_half_open_interval():
    midnight = datetime(2026, 12, 1, tzinfo=UTC)
    assert slots(midnight, midnight + timedelta(hours=2), 60) == [
        midnight, midnight + timedelta(hours=1),
    ]
    assert slots(midnight + timedelta(minutes=5), midnight + timedelta(hours=1, minutes=5), 60) == [
        midnight + timedelta(hours=1),
    ]
    assert slots(midnight, midnight, 60) == []


def test_slots_stay_hourly_in_utc_across_a_daylight_saving_transition():
    warsaw = ZoneInfo('Europe/Warsaw')
    start = datetime(2026, 3, 29, 1, tzinfo=warsaw)
    end = datetime(2026, 3, 29, 5, tzinfo=warsaw)
    assert slots(start, end, 60) == [datetime(2026, 3, 29, hour, tzinfo=UTC) for hour in range(3)]


@pytest.mark.parametrize('resolution', [0, -60])
def test_slots_reject_invalid_resolution(resolution):
    now = datetime(2026, 12, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match='positive resolution'):
        slots(now, now, resolution)
