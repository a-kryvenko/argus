from datetime import UTC, datetime, timedelta

import requests

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, utc_time


class UsgsDst1mScout(Scout):
    NAME = "usgs.dst.1m"
    SERVICE = "USGS Geomagnetism Program"
    DESCRIPTION = "One-minute Dst geomagnetic index (Dst3 channel)"
    URL = "https://geomag.usgs.gov/ws/data/"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        end = datetime.now(UTC)
        params = {
            "id": "USGS",
            "elements": "Dst3",
            "type": "variation",
            "sampling_period": 60,
            "format": "json",
            "starttime": (end - timedelta(hours=6)).isoformat(),
            "endtime": end.isoformat(),
        }
        response = requests.get(cls.URL, params=params, timeout=25)
        response.raise_for_status()
        payload = response.json()
        channel = next((item for item in payload["values"] if item.get("id") == "Dst3"), None)
        if channel is None:
            raise ValueError("Missing USGS Dst3 channel")
        samples = Samples(cls.get_name())
        for stamp, value in zip(payload["times"], channel["values"], strict=True):
            at = utc_time(stamp)
            if at.second or at.microsecond:
                raise ValueError("Expected minute Dst3 timestamp")
            # USGS pads the requested interval with nulls.
            if value is not None:
                samples.add(at, "geo.dst", value, accepts=lambda dst: abs(dst) < 9999)
        return samples.observations()
