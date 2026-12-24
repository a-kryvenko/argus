from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time


class SwpcF107Scout(Scout):
    NAME = "swpc.f107"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "Observed F10.7 radio flux"
    URL = "https://services.swpc.noaa.gov/json/f107_cm_flux.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = json_records(cls.URL)
        samples = Samples(cls.get_name())
        for row in records:
            at = utc_time(row["time_tag"])
            samples.add(at, "solar.f107", row["flux"])
        return samples.observations()
