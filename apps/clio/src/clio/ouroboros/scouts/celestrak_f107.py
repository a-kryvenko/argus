"""Observed F10.7 and published trailing 81-day means from CelesTrak.

Format: https://celestrak.org/SpaceData/SpaceWx-format.php
"""

import csv
from datetime import UTC, datetime
from io import StringIO
from typing import ClassVar

import requests

from clio.db.models.raw_observation import RawObservation
from clio.ouroboros.scouts import Scout
from clio.ouroboros.scouts._numeric import Samples


class CelestrakF107Scout(Scout):
    NAME = "celestrak.f107"
    SERVICE = "CelesTrak"
    DESCRIPTION = "Daily observed F10.7 radio flux and its trailing 81-day mean"
    URL = "https://celestrak.org/SpaceData/SW-Last5Years.csv"
    # Daily values in a multi-year file; avoid frequent downloads from CelesTrak.
    POLL_INTERVAL = 60 * 60 * 6
    COLUMNS: ClassVar[dict[str, str]] = {
        "solar.f107": "F10.7_OBS",
        "solar.f107.81mean": "F10.7_OBS_LAST81",
    }

    @classmethod
    def fetch(cls) -> list[RawObservation]:
        response = requests.get(cls.URL, timeout=15)
        response.raise_for_status()
        samples = Samples(cls.get_name())
        rows = csv.DictReader(StringIO(response.text))
        missing = {"DATE", "F10.7_DATA_TYPE", *cls.COLUMNS.values()}.difference(
            rows.fieldnames or []
        )
        if missing:
            raise ValueError(
                "Unexpected CelesTrak CSV format; missing: " + ", ".join(sorted(missing))
            )

        seen = set()
        for row in rows:
            if row["F10.7_DATA_TYPE"] != "OBS":
                continue

            day = datetime.strptime(row["DATE"], "%Y-%m-%d").replace(tzinfo=UTC)
            if day in seen:
                raise ValueError("Duplicate observation dates in CelesTrak CSV")
            seen.add(day)

            # Ottawa used 17 UT; Penticton has used 20 UT since June 1991.
            hour = 17 if day < datetime(1991, 6, 1, tzinfo=UTC) else 20
            observed_at = day.replace(hour=hour)
            if observed_at >= samples.received_at:
                continue

            for metric, column in cls.COLUMNS.items():
                samples.add(observed_at, metric, row[column], accepts=lambda value: value > 0)

        return samples.observations()
