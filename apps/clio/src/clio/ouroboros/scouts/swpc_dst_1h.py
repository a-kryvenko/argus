from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time


class SwpcDst1hScout(Scout):
    NAME = "swpc.dst.1h"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "Hourly Kyoto Dst geomagnetic index"
    URL = "https://services.swpc.noaa.gov/products/kyoto-dst.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = json_records(cls.URL)
        samples = Samples(cls.get_name())
        for row in records:
            at = utc_time(row["time_tag"])
            if at.minute or at.second or at.microsecond:
                raise ValueError("Expected hourly Dst timestamp")
            samples.add(at, "geo.dst", row["dst"], accepts=lambda dst: abs(dst) < 9999)
        return samples.observations()
