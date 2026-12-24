from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time


class SwpcKp3hScout(Scout):
    NAME = "swpc.kp.3h"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "Three-hour planetary Kp index and running ap"
    URL = "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = json_records(cls.URL)
        samples = Samples(cls.get_name())
        for row in records:
            at = utc_time(row["time_tag"])
            if at.hour % 3 or at.minute or at.second or at.microsecond:
                raise ValueError("Expected three-hour Kp timestamp")
            flagged = row.get("station_count") == 0
            samples.add(at, "geo.kp", row["Kp"], flagged=flagged, accepts=lambda kp: 0 <= kp <= 9)
            if "a_running" in row or flagged:
                samples.add(at, "geo.ap", row.get("a_running"), flagged=flagged)
        return samples.observations()
