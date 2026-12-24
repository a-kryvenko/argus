"""Disabled: no service reads HMI. Remove the leading underscore from the file name to collect it again."""
from datetime import UTC, datetime

import requests

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout


class SdoAiaHmiNrtScout(Scout):
    NAME = "sdo.aia.hmi.nrt"
    SERVICE = "Stanford JSOC"
    DESCRIPTION = "Hourly near-real-time SDO/HMI line-of-sight magnetograms"
    BASE_URL = "https://jsoc1.stanford.edu/data/hmi/fits"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        slot = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        # HMI filenames use the nominal hour with a TAI suffix.
        url = (
            f"{cls.BASE_URL}/{slot:%Y/%m/%d}/"
            f"hmi.M_720s_nrt.{slot:%Y%m%d_%H0000}_TAI.fits"
        )
        response = requests.head(url, timeout=10, allow_redirects=True)
        if response.status_code == 404:
            return []
        response.raise_for_status()

        return [
            RawObservation(
                received_at=datetime.now(UTC),
                observed_at=slot,
                metric="sdo.aia.hmi.nrt",
                value=url,
                source=cls.get_name(),
                quality="good",
            )
        ]
