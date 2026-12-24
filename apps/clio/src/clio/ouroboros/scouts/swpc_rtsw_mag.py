from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples
from clio.ouroboros.scouts._swpc import active_wind


class SwpcRtswMagScout(Scout):
    NAME = "swpc.rtsw.mag"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "One-minute interplanetary magnetic field: Bx, By, Bz (GSM) and Bt"
    URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = active_wind(cls.URL)
        samples = Samples(cls.get_name())
        for at, row in records.items():
            flagged = row.get("overall_quality") not in (None, 0)
            for axis in ("bx", "by", "bz"):
                samples.add(
                    at,
                    f"wind.{axis}",
                    row[f"{axis}_gsm"],
                    spacecraft=row["source"], flagged=flagged,
                    accepts=lambda value: value > -9999,
                )
            samples.add(at, "wind.bt", row["bt"], spacecraft=row["source"], flagged=flagged)
        return samples.observations()
