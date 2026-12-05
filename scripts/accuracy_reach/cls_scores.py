"""Pair F10.7 forecasts with the last eligible CNES/CLS release for each target day."""

import numpy as np
import pandas as pd

from solar_common import OUT, STORE, WORK
from solar_curves import HOURLY, YEARS, f107_forecasts, scores


def match_forecasts(cases: pd.DataFrame, releases: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "year",
        "lead_hours",
        "issue_time",
        "valid_time",
        "truth",
        "prediction",
        "noaa",
        "noaa_issue",
        "noaa_product",
    ]
    base = cases[columns].sort_values("issue_time")
    if base.duplicated(["valid_time", "lead_hours"]).any():
        raise ValueError("Duplicate F10.7 forecast for the same target date and lead")
    cls = releases.rename(
        columns={
            "target_date": "valid_time",
            "created_utc": "cls_issue",
            "available_utc": "cls_available",
            "f107": "cls",
        }
    ).copy()
    for column in ("valid_time", "cls_issue", "cls_available"):
        cls[column] = pd.to_datetime(cls[column], utc=True).astype(
            base.issue_time.dtype
        )
    required = [
        "valid_time",
        "cls_issue",
        "cls_available",
        "cls",
        "f107_flag",
        "source_file",
    ]
    if (
        cls[required].isna().any().any()
        or not np.isfinite(cls.cls).all()
        or not (cls.f107_flag.astype(int) & 8).eq(8).all()
        or (cls.cls_issue > cls.cls_available).any()
    ):
        raise ValueError("Invalid CLS timestamp, value or forecast flag")
    if cls.duplicated(["valid_time", "cls_issue"]).any():
        raise ValueError("Multiple CLS releases for a target at the same creation time")
    # A late FTP upload of an older bulletin must not supersede a newer published issue.
    cls = cls.sort_values(["cls_available", "cls_issue"])
    cls = cls.loc[cls.cls_issue.eq(cls.groupby("valid_time").cls_issue.cummax())]
    matched = pd.merge_asof(
        base,
        cls,
        by="valid_time",
        left_on="issue_time",
        right_on="cls_available",
        direction="backward",
    )
    if (matched.cls_available > matched.issue_time).any() or (
        matched.noaa_issue > matched.issue_time
    ).any():
        raise ValueError("External forecast published after the Argus cutoff")
    return matched.sort_values(["year", "valid_time", "lead_hours"])


def shared_scores(cases: pd.DataFrame) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([YEARS, HOURLY], names=["year", "lead_hours"])
    comparable = cases.dropna(subset=["truth", "prediction", "noaa", "cls"]).copy()
    for model, column in [("argus", "prediction"), ("noaa", "noaa"), ("cls", "cls")]:
        comparable[f"{model}_paired"] = (comparable[column] - comparable.truth).abs()
    groups = comparable.groupby(["year", "lead_hours"])
    result = groups[["argus_paired", "noaa_paired", "cls_paired"]].mean().reindex(index)
    result.insert(0, "paired_n", groups.size().reindex(index, fill_value=0))
    return result.reset_index()


def run() -> None:
    cases = f107_forecasts()
    groups = ["year", "lead_hours"]
    reference = pd.read_csv(OUT / "curves.csv")
    reference = reference.loc[reference.target.eq("f107")].set_index(groups)
    baseline = scores("f107", cases).set_index(groups).reindex(reference.index)
    np.testing.assert_array_equal(baseline.paired_n, reference.paired_n)
    metrics = ["argus_paired", "noaa_paired"]
    np.testing.assert_allclose(
        baseline[metrics], reference[metrics], rtol=1e-8, equal_nan=True
    )
    releases = pd.read_csv(STORE.parent / "cls/forecasts.csv")
    matched = match_forecasts(cases, releases)
    result = shared_scores(matched).set_index(groups)
    if (result.paired_n > reference.paired_n).any():
        raise ValueError("Three-provider population exceeds the Argus/NOAA pairs")
    same = result.paired_n.eq(reference.paired_n)
    np.testing.assert_allclose(
        result.loc[same, metrics],
        reference.loc[same, metrics],
        rtol=1e-8,
        equal_nan=True,
    )
    matched.to_parquet(WORK / "f107_cls_cases.parquet", index=False)
    result.to_csv(OUT / "f107_cls_curve.csv", float_format="%.10g")


if __name__ == "__main__":
    run()
