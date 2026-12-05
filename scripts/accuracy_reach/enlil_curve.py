"""Reconstruct archived NOAA L1 fields at each exact issue-to-target lead."""

import pandas as pd

from .enlil import STORE


def enlil_by_lead(
    year: int, variables: tuple[str, ...], max_lead: int = 96
) -> pd.DataFrame:
    """Return one eligible NOAA L1 run per target hour and requested lead."""
    start = pd.Timestamp(year, 1, 1, tz="UTC")
    runs = pd.read_parquet(
        STORE / "runs_hourly.parquet",
        columns=["valid_time", *variables, "created_at", "ready_at", "run"],
        filters=[
            ("valid_time", ">=", start),
            ("valid_time", "<", start + pd.DateOffset(years=1)),
        ],
    )
    # Within each target, the last eligible row must be the newest model
    # creation (then archive key), even when public releases arrive out of order.
    runs = runs.sort_values(["valid_time", "created_at", "run"])
    notice = runs.valid_time - runs.ready_at
    parts = []
    for lead in range(1, max_lead + 1):
        ahead = pd.Timedelta(hours=lead)
        selected = runs.loc[notice >= ahead].drop_duplicates("valid_time", keep="last")
        parts.append(
            selected.assign(issue_time=selected.valid_time - ahead, lead_hours=lead)
        )
    return pd.concat(parts, ignore_index=True)


def wind_speed_by_lead(year: int) -> pd.DataFrame:
    return enlil_by_lead(year, ("v",))
