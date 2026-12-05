"""Group the existing blind L1 replay by one-hour bands of actual forecast lead."""

import numpy as np
import pandas as pd

from .fast_wind import OUT, wind_errors
from .geomag_ordinal import STORE
from .geomag_scores import pair_noaa


def geomagnetic_errors() -> pd.DataFrame:
    bulletins = pd.read_parquet(STORE / "noaa_targets.parquet")
    frames = []
    for year in (2024, 2025, 2026):
        fast = pd.read_parquet(STORE / f"fast_kp_{year}.parquet")
        keys = ["issue_time", "valid_time"]
        paired = pair_noaa(fast, bulletins)
        fast = fast.merge(
            paired[keys + ["noaa_kp", "noaa_ap"]],
            on=keys,
            how="left",
            validate="one_to_one",
        )
        for field in ("kp", "ap"):
            point = fast["median" if field == "kp" else "q50"]
            reference = fast["noaa_" + field]
            observed = fast[field]
            for threshold in (0, 4, 5, 6) if field == "kp" else (0,):
                if threshold:
                    event = observed.ge(threshold)
                    argus_loss = (fast[f"p{threshold}"] - event.astype(float)) ** 2
                    noaa_loss = (
                        reference.ge(threshold)
                        .ne(event)
                        .where(reference.notna())
                        .astype(float)
                    )
                else:
                    argus_loss = (point - observed).abs()
                    noaa_loss = (reference - observed).abs()
                frames.append(
                    pd.DataFrame(
                        dict(
                            year=year,
                            stage=0,
                            target=field,
                            threshold=threshold,
                            hours_to_start=fast.lead_minutes_start / 60,
                            argus_error=argus_loss,
                            noaa_error=noaa_loss,
                        )
                    )
                )
    return pd.concat(frames, ignore_index=True)


def run() -> None:
    wind = (
        wind_errors()
        .sort_values(["issue", "trigger"])
        .drop_duplicates(
            ["year", "target", "threshold", "stage", "valid_time"], keep="last"
        )
    )
    fields = [
        "year",
        "stage",
        "target",
        "threshold",
        "hours_to_start",
        "argus_error",
        "noaa_error",
    ]
    data = pd.concat([wind[fields], geomagnetic_errors()], ignore_index=True)
    if not data.hours_to_start.between(0, 5).all():
        raise ValueError("Unexpected post-detection lead")
    # UTC interval starts can coincide with issue. Include exact zero in the first band.
    data["lead_hours"] = np.maximum(1, np.ceil(data.hours_to_start)).astype(int)
    data["paired_loss"] = data.argus_error.where(data.noaa_error.notna())
    groups = ["year", "stage", "target", "threshold", "lead_hours"]
    scores = data.groupby(groups).agg(
        argus_n=("argus_error", "count"),
        argus=("argus_error", "mean"),
        paired_n=("noaa_error", "count"),
        argus_paired=("paired_loss", "mean"),
        noaa_paired=("noaa_error", "mean"),
    )
    scores.to_csv(OUT / "lead_bands.csv", float_format="%.9g")


if __name__ == "__main__":
    run()
