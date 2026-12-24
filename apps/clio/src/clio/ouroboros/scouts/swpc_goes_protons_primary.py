from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._swpc import proton_flux


class SwpcGoesProtonsPrimaryScout(Scout):
    NAME = "swpc.goes.protons.primary"
    SERVICE = "NOAA SWPC"
    DESCRIPTION = "Five-minute ≥10 and ≥100 MeV proton flux from the primary GOES satellite"
    URL = "https://services.swpc.noaa.gov/json/goes/primary/integral-protons-6-hour.json"

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        return proton_flux(cls.URL, cls.get_name())
