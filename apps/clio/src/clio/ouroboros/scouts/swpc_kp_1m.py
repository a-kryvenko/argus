from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples, json_records, utc_time

# GFZ standard ap equivalents indexed by thirds of Kp (Matzka et al., 2021, Table 3).
AP_BY_THIRD = (0, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 22, 27, 32, 39,
               48, 56, 67, 80, 94, 111, 132, 154, 179, 207, 236, 300, 400)


class SwpcKp1mScout(Scout):
    NAME = "swpc.kp.1m"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "One-minute estimated planetary Kp index and derived ap"
    URL = "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        records = json_records(cls.URL)
        samples = Samples(cls.get_name())
        for row in records:
            at = utc_time(row["time_tag"])
            if at.second or at.microsecond:
                raise ValueError("Expected minute Kp timestamp")
            samples.add(at, "geo.kp", row["estimated_kp"], accepts=lambda kp: 0 <= kp <= 9)
        # The minute feed has no ap, so publish the standard equivalent of each valid Kp.
        rows = samples.observations()
        for row in rows:
            if row.quality == "good":
                samples.add(row.observed_at, "geo.ap", AP_BY_THIRD[round(float(row.value) * 3)])
        return samples.observations()
