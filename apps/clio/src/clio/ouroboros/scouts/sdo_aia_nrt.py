from datetime import UTC, datetime

import requests

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout


class SdoAiaNrtScout(Scout):
    NAME = "sdo.aia.nrt"
    SERVICE = "Stanford JSOC"
    DESCRIPTION = "Hourly near-real-time SDO/AIA images at 171 and 211 Å"
    BASE_URL = "https://jsoc1.stanford.edu/data/aia/synoptic/nrt"
    # Only PROSWIN reads these images. Uncomment a channel to collect it again.
    WAVELENGTHS = (
        # 94,
        # 131,
        171,
        # 193,
        211,
        # 304,
        # 335,
        # 1600,
    )

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        slot = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        observations = []
        for wavelength in cls.WAVELENGTHS:
            url = (
                f"{cls.BASE_URL}/{slot:%Y/%m/%d/H%H00}/"
                f"AIA{slot:%Y%m%d_%H0000}_{wavelength:04d}.fits"
            )
            response = requests.head(url, timeout=10, allow_redirects=True)
            if response.status_code == 404:
                continue

            response.raise_for_status()

            observations.append(RawObservation(
                received_at=datetime.now(UTC),
                observed_at=slot,
                metric=f"sdo.aia.{wavelength:03d}.nrt",
                value=url,
                source=cls.get_name(),
                quality="good",
            ))

        return observations
