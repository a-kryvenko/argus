from datetime import UTC, datetime, timedelta
from typing import ClassVar

import requests

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples


class SetSolfsmyScout(Scout):
    NAME = "set.solfsmy"
    SERVICE = "Space Environment Technologies"
    DESCRIPTION = "Centered 81-day means of the F10.7, S10, M10 and Y10 solar indices"
    URL = "https://sol.spacenvironment.net/JB2008/indices/SOLFSMY.TXT"
    # Daily values in a full-history file; avoid frequent downloads.
    POLL_INTERVAL = 60 * 60 * 6
    COLUMNS: ClassVar[dict[str, int]] = {
        "solar.f107.81mean": 4,
        "solar.s10.81mean": 6,
        "solar.m10.81mean": 8,
        "solar.y10.81mean": 10,
    }

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        response = requests.get(cls.URL, timeout=30)
        response.raise_for_status()
        samples = Samples(cls.get_name())
        seen = set()
        for line in response.text.splitlines():
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            if len(fields) not in (11, 12):
                raise ValueError("Unexpected SOLFSMY columns")
            day = datetime.strptime(f"{fields[0]} {fields[1]}", "%Y %j").replace(tzinfo=UTC)
            if day.year != int(fields[0]) or day in seen:
                raise ValueError("Invalid or duplicate SOLFSMY date")
            seen.add(day)
            # The centered 81-day window ends 40 days after its label.
            at = day + timedelta(days=40, hours=12)
            for metric, column in cls.COLUMNS.items():
                samples.add(at, metric, fields[column], accepts=lambda value: value > 0)
        if not seen:
            raise ValueError("Empty SOLFSMY feed")
        return samples.observations()
