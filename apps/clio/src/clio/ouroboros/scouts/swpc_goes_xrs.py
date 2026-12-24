from typing import ClassVar

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._swpc import goes_flux


class SwpcGoesXrsScout(Scout):
    NAME = "swpc.goes.xrs"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "One-minute GOES solar X-ray flux in the 0.05–0.4 and 0.1–0.8 nm bands"
    URL = "https://services.swpc.noaa.gov/json/goes/primary/xrays-6-hour.json"
    BANDS: ClassVar[dict[str, str]] = {"0.05-0.4nm": "xrs.a", "0.1-0.8nm": "xrs.b"}

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        return goes_flux(cls.URL, cls.get_name(), cls.BANDS, minutes=1)
