from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time


class SwpcGoesXrayBackgroundScout(Scout):
    NAME = "swpc.goes.xray.background"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "GOES solar X-ray background flux"
    URL = "https://services.swpc.noaa.gov/json/goes/primary/xray-background-7-day.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = json_records(cls.URL)
        samples = Samples(cls.get_name())
        for row in records:
            at = utc_time(row["time_tag"])
            samples.add(at, "goes.xray.background", row["background"])
        return samples.observations()
