"""Join registered hourly total-field probabilities to the availability-gated ENLIL archive."""

import numpy as np
import pandas as pd

from .geomag_ordinal import REPORT, ROOT, STORE
from .geomag_scores import paired_rows


def run() -> None:
    noaa = pd.read_parquet(ROOT / "data/mnt/accuracy_reach/enlil/hourly.parquet")
    keys = ["issue_time", "valid_time", "lead_hours"]
    assert not noaa.duplicated(keys).any()
    assert (noaa.ready_at <= noaa.issue_time).all()
    noaa = noaa[np.isfinite(noaa.bt_vector)]
    summary = []
    for year in (2024, 2025, 2026):
        cases = pd.read_parquet(STORE / f"bt_{year}.parquet")
        paired = cases.merge(
            noaa[keys + ["bt_vector", "run", "created_at", "ready_at"]].rename(
                columns={"bt_vector": "bt"}
            ),
            on=keys,
            validate="one_to_one",
        )
        paired.to_parquet(STORE / f"enlil_bt_{year}.parquet", index=False)
        for h, group in cases.groupby("lead_hours"):
            part = paired[paired.lead_hours.eq(h)]
            info = {
                "test_year": year,
                "target": "bt",
                "lead_hours": int(h),
                "n": len(part),
                "argus_n": len(group),
                "runs": part.run.nunique(),
                "first_valid": part.valid_time.min(),
                "last_valid": part.valid_time.max(),
            }
            rows = (
                paired_rows(part, "bt", "bt")
                if len(part)
                else [{"metric": f"brier_ge{k}"} for k in (5, 10, 15)]
            )
            summary.extend(info | row for row in rows)
    pd.DataFrame(summary).to_csv(
        REPORT / "paired_enlil.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    run()
