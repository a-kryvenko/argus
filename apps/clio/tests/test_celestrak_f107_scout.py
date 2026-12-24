from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
import requests
from clio.ouroboros.scouts.celestrak_f107 import CelestrakF107Scout

HEADER = "DATE,F10.7_DATA_TYPE,F10.7_OBS,F10.7_OBS_LAST81\n"


def test_fetch_raw_flux_and_trailing_mean(monkeypatch):
    response = Mock(text=HEADER + (
        "1991-05-31,OBS,90.0,\n"
        "1991-06-01,OBS,-1,110\n"
        "1991-06-02,INT,91,111\n"
        "1991-06-03,PRD,92,112\n"
        "2099-01-01,OBS,93,113\n"
    ))
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    start = datetime.now(UTC)
    rows = CelestrakF107Scout.fetch()
    assert all(start <= row.received_at <= datetime.now(UTC) for row in rows)
    assert all(row.source == CelestrakF107Scout.get_name() for row in rows)
    ottawa = datetime(1991, 5, 31, 17, tzinfo=UTC)
    penticton = datetime(1991, 6, 1, 20, tzinfo=UTC)
    assert [(r.observed_at, r.metric, r.value, r.quality) for r in rows] == [
        (ottawa, "solar.f107", "90.0", "good"),
        (ottawa, "solar.f107.81mean", "", "bad"),
        (penticton, "solar.f107", "-1", "bad"),
        (penticton, "solar.f107.81mean", "110", "good"),
    ]


def test_duplicate_observation_dates_fail(monkeypatch):
    response = Mock(text=HEADER + "2020-01-01,OBS,90,110\n" * 2)
    monkeypatch.setattr(requests, "get", Mock(return_value=response))
    with pytest.raises(ValueError, match="Duplicate"):
        CelestrakF107Scout.fetch()
