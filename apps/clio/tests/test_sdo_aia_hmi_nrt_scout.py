from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
import requests
from clio.ouroboros.scouts import _sdo_aia_hmi_nrt as sdo_aia_hmi_nrt


def test_fetch_hmi_link(monkeypatch):
    now = datetime(2026, 1, 2, 3, 17, 15, 123, tzinfo=UTC)
    monkeypatch.setattr(sdo_aia_hmi_nrt, "datetime", Mock(now=Mock(return_value=now)))
    probe = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr(requests, "head", probe)

    row, = sdo_aia_hmi_nrt.SdoAiaHmiNrtScout.fetch()

    assert row.source == "sdo.aia.hmi.nrt"
    assert row.metric == "sdo.aia.hmi.nrt"
    assert row.quality == "good"
    assert row.received_at == now
    assert row.observed_at == datetime(2026, 1, 2, 3, tzinfo=UTC)
    assert row.value == (
        "https://jsoc1.stanford.edu/data/hmi/fits/2026/01/02/"
        "hmi.M_720s_nrt.20260102_030000_TAI.fits"
    )
    probe.assert_called_once_with(row.value, timeout=10, allow_redirects=True)


def test_fetch_skips_missing_hmi_file(monkeypatch):
    monkeypatch.setattr(requests, "head", Mock(return_value=Mock(status_code=404)))
    assert sdo_aia_hmi_nrt.SdoAiaHmiNrtScout.fetch() == []


def test_fetch_propagates_server_errors(monkeypatch):
    response = requests.Response()
    response.status_code = 503
    monkeypatch.setattr(requests, "head", Mock(return_value=response))
    with pytest.raises(requests.HTTPError, match="503"):
        sdo_aia_hmi_nrt.SdoAiaHmiNrtScout.fetch()
