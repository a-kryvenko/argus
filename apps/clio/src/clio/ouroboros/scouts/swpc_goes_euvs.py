from typing import ClassVar

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time


class SwpcGoesEuvsScout(Scout):
    NAME = "swpc.goes.euvs"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "GOES solar EUV and Lyman-alpha line irradiance, Mg II index and distance correction factor"
    URL = "https://services.swpc.noaa.gov/json/goes/primary/euvs-1-day.json"
    LINES: ClassVar[dict[str, str]] = {
        "256": "goes.euv.256",
        "284": "goes.euv.284",
        "304": "goes.euv.304",
        "1175": "goes.euv.1175",
        "1216": "goes.lya.1216",
        "1335": "goes.euv.1335",
        "1405": "goes.euv.1405",
        "mgii_index": "goes.mgii.index",
    }

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = json_records(cls.URL)
        samples = Samples(cls.get_name())
        for row in records:
            at = utc_time(row["time_tag"])
            metric = cls.LINES.get(str(row["line"]))
            if metric is None:
                continue
            flags = row.get("flags") or {}
            flagged = any(flags.get(key) for key in ("eclipse", "lunar_transit", "geocorona"))
            factor = row["au_factor"]
            samples.add(at, "goes.au.factor", factor, accepts=lambda value: value > 0)
            samples.add(at, metric, row["value"], flagged=flagged)
        return samples.observations()
