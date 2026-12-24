from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._swpc import proton_flux


class SwpcGoesProtonsSecondaryScout(Scout):
    NAME = "swpc.goes.protons.secondary"
    URL = "https://services.swpc.noaa.gov/json/goes/secondary/integral-protons-6-hour.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        return proton_flux(cls.URL, cls.get_name())
