"""Verify geomagnetic forecasts at every served hourly lead in the REACH comparison."""

import numpy as np
import pandas as pd

from . import geomag_hourly, geomag_ordinal
from .geomag_ordinal import REPORT, STORE
from .geomag_scores import pair_noaa
from .enlil_curve import enlil_by_lead

YEARS = (2024, 2025, 2026)
MAX_LEAD = {"ordinal": 48, "bt": 24, "bs": 48, "dst": 96}
KEY = ["issue_time", "valid_time", "lead_hours"]


def losses(cases: pd.DataFrame, family: str, use_noaa: bool) -> dict[str, pd.Series]:
    result = {}
    if family == "ordinal":
        result["kp"] = (
            (cases.noaa_kp if use_noaa else cases["median"]).sub(cases.kp).abs()
        )
        result["ap"] = (cases.noaa_ap if use_noaa else cases.q50).sub(cases.ap).abs()
        target, actual, levels = "kp", cases.kp, (4, 5, 6)
    elif family == "dst":
        return {"dst": cases.q50.sub(cases.truth).abs()}
    else:
        target, actual, levels = family, cases.truth, (5, 10, 15)
    for k in levels:
        if use_noaa:
            forecast = cases["noaa_kp" if target == "kp" else "bt_vector"]
            probability = forecast.ge(k).astype(float)
        else:
            probability = cases[f"p{k}"]
        result[f"{target}{k}"] = (probability - actual.ge(k).astype(float)) ** 2
    return result


def summarize(cases: pd.DataFrame, family: str, *, use_noaa: bool) -> pd.DataFrame:
    values = pd.DataFrame(losses(cases, family, use_noaa), index=cases.index)
    if not np.isfinite(values).all(axis=None):
        raise ValueError(f"Unverified or missing error for {family}")
    grouped = values.groupby(cases.lead_hours)
    scores = (
        grouped.mean()
        .rename_axis(columns="target")
        .stack()
        .rename("loss")
        .reset_index()
    )
    sizes = grouped.size().rename("n")
    return scores.join(sizes, on="lead_hours", validate="many_to_one")


def check_anchors(curves: pd.DataFrame) -> None:
    def reference(path, labels):
        frame = pd.read_csv(REPORT / path).rename(columns={"test_year": "year"})
        frame = frame.loc[
            frame.metric.isin(labels) | frame.metric.str.startswith(("brier_ge", "ge"))
        ].copy()
        suffix = frame.metric.str.replace(r"^(brier_)?ge", "", regex=True)
        frame["target"] += suffix.where(~frame.metric.isin(labels), "")
        return frame

    keys = ["year", "target", "lead_hours"]
    own = reference("scores.csv", ["point"])
    own["expected"] = own.mae.fillna(own.brier)
    check = own.merge(curves, on=keys, validate="one_to_one", how="left")
    np.testing.assert_array_equal(check.argus_n, check.n)
    np.testing.assert_allclose(check.argus, check.expected, rtol=1e-7, atol=1e-9)
    paired = pd.concat(
        [reference(name, ["mae"]) for name in ("paired_swpc.csv", "paired_enlil.csv")]
    )
    check = paired.merge(
        curves, on=keys, validate="one_to_one", how="left", suffixes=("_expected", "")
    )
    np.testing.assert_array_equal(check.paired_n, check.n)
    np.testing.assert_allclose(
        check.argus_paired, check.argus_expected, rtol=1e-7, atol=1e-9
    )
    np.testing.assert_allclose(check.noaa_paired, check.noaa, rtol=1e-7, atol=1e-9)


def run() -> None:
    swpc = pd.read_parquet(STORE / "noaa_targets.parquet")
    output = []
    for year in YEARS:
        for family, max_lead in MAX_LEAD.items():
            leads = tuple(range(1, max_lead + 1))
            cases = (
                geomag_ordinal.forecast(year, leads)
                if family == "ordinal"
                else geomag_hourly.forecast(family, year, leads)
            )
            if (
                cases.duplicated(KEY).any()
                or (cases.valid_time - cases.issue_time)
                .ne(pd.to_timedelta(cases.lead_hours, unit="h"))
                .any()
            ):
                raise ValueError(f"Invalid issued target at {year}/{family}")
            own = summarize(cases, family, use_noaa=False).rename(
                columns={"loss": "argus", "n": "argus_n"}
            )
            if family in ("ordinal", "bt"):
                if family == "ordinal":
                    matched = pair_noaa(cases, swpc)
                else:
                    noaa = enlil_by_lead(year, ("bt_vector",), max_lead).dropna(
                        subset="bt_vector"
                    )
                    matched = cases.merge(
                        noaa[KEY + ["bt_vector", "ready_at"]],
                        on=KEY,
                        validate="one_to_one",
                    )
                    if (matched.ready_at > matched.issue_time).any():
                        raise ValueError("Ineligible ENLIL comparison")
                argus = summarize(matched, family, use_noaa=False).rename(
                    columns={"loss": "argus_paired", "n": "paired_n"}
                )
                peer = (
                    summarize(matched, family, use_noaa=True)
                    .rename(columns={"loss": "noaa_paired"})
                    .drop(columns="n")
                )
                own = own.merge(
                    argus,
                    on=["target", "lead_hours"],
                    how="left",
                    validate="one_to_one",
                ).merge(
                    peer, on=["target", "lead_hours"], how="left", validate="one_to_one"
                )
            else:
                own = own.assign(paired_n=0, argus_paired=np.nan, noaa_paired=np.nan)
            if set(own.lead_hours) != set(leads):
                raise ValueError(f"Incomplete supported horizons for {year}/{family}")
            output.append(own.assign(year=year))
            print(f"{year} {family}: {len(cases)} cases, {max_lead} leads", flush=True)
    scores = pd.concat(output, ignore_index=True)
    check_anchors(scores)
    scores.sort_values(["target", "year", "lead_hours"]).to_csv(
        REPORT / "hourly_curves.csv",
        columns=[
            "target",
            "year",
            "lead_hours",
            "argus_n",
            "argus",
            "paired_n",
            "argus_paired",
            "noaa_paired",
        ],
        index=False,
        float_format="%.9g",
    )


if __name__ == "__main__":
    run()
