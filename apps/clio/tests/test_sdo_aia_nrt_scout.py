from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
import requests
from clio.ouroboros.scouts import sdo_aia_nrt


def test_fetch_available_aia_links(monkeypatch):
    now = datetime(2026, 1, 2, 3, 17, tzinfo=UTC)
    monkeypatch.setattr(sdo_aia_nrt, "datetime", Mock(now=Mock(return_value=now)))

    probe = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr(requests, "head", probe)
    rows = sdo_aia_nrt.SdoAiaNrtScout.fetch()

    assert probe.call_count == 2
    assert all(call.kwargs["timeout"] == 10 for call in probe.call_args_list)
    assert {row.metric for row in rows} == {"sdo.aia.171.nrt", "sdo.aia.211.nrt"}
    for row in rows:
        assert row.source == "sdo.aia.nrt"
        assert row.quality == "good"
        assert row.received_at == now
        assert row.observed_at == now.replace(minute=0)
        wavelength = row.metric.split(".")[2].zfill(4)
        assert row.value == (
            "https://jsoc1.stanford.edu/data/aia/synoptic/nrt/2026/01/02/H0300/"
            f"AIA20260102_030000_{wavelength}.fits"
        )


def test_fetch_skips_unpublished_files(monkeypatch):
    def head(url, **kwargs):
        return Mock(status_code=404 if url.endswith("_0171.fits") else 200)

    monkeypatch.setattr(requests, "head", head)
    assert [row.metric for row in sdo_aia_nrt.SdoAiaNrtScout.fetch()] == ["sdo.aia.211.nrt"]


def test_fetch_propagates_server_errors(monkeypatch):
    response = requests.Response()
    response.status_code = 503
    monkeypatch.setattr(requests, "head", Mock(return_value=response))
    with pytest.raises(requests.HTTPError, match="503"):
        sdo_aia_nrt.SdoAiaNrtScout.fetch()
