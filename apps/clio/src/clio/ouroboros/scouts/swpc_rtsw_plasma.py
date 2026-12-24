from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples
from clio.ouroboros.scouts._swpc import active_wind


class SwpcRtswPlasmaScout(Scout):
    NAME = "swpc.rtsw.plasma"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "One-minute solar wind proton speed, density and temperature"
    URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = active_wind(cls.URL)
        samples = Samples(cls.get_name())
        for at, row in records.items():
            flagged = row.get("overall_quality") not in (None, 0)
            samples.add(at, "wind.v", row["proton_speed"], spacecraft=row["source"], flagged=flagged)
            samples.add(at, "wind.n", row["proton_density"], spacecraft=row["source"], flagged=flagged)
            samples.add(at, "wind.t", row["proton_temperature"], spacecraft=row["source"], flagged=flagged)
        return samples.observations()
