"""Verify every available solar-product lead with each test year's frozen model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
import pandas as pd

from solar_atmosphere import density_forecasts
from solar_common import OUT, STORE, WORK
from solar_dtc import dtc_forecasts
from solar_f107 import DailyF107Forecaster, archives, daily_forecasts
from solar_wam_download import observations

HOURLY = tuple(range(1, 97))
YEARS = (2024, 2025, 2026)


def f107_forecasts() -> pd.DataFrame:
    observed, forecasts = archives()
    rows = []
    for year in YEARS:
        params = json.loads((WORK / f"f107_parameters_{year}.json").read_text())
        model = DailyF107Forecaster(
            {"schema_version": 1, "max_age_days": 3, "days": params}
        )
        rows.extend(daily_forecasts(model, year, observed, forecasts, HOURLY))
    return pd.DataFrame(rows).rename(columns={"q50": "prediction"})


def scores(target: str, cases: pd.DataFrame) -> pd.DataFrame:
    cases = cases.dropna(subset=["truth", "prediction"]).copy()
    cases["error"] = (cases.prediction - cases.truth).abs()
    cases["paired_error"] = cases.error.where(cases.noaa.notna())
    cases["noaa_error"] = (cases.noaa - cases.truth).abs()
    table = (
        cases.groupby(["year", "lead_hours"])
        .agg(
            argus_n=("error", "size"),
            argus=("error", "mean"),
            paired_n=("noaa_error", "count"),
            argus_paired=("paired_error", "mean"),
            noaa_paired=("noaa_error", "mean"),
        )
        .reset_index()
    )
    table.insert(0, "target", target)
    return table


def density_year(year: int) -> None:
    obs = observations()
    year_obs = obs.loc[obs.target_time.dt.year.eq(year)].reset_index(drop=True)
    data = density_forecasts(year_obs, tuple(range(1, 49)))
    data.to_parquet(WORK / f"density_hourly_{year}.parquet", index=False)


def combine() -> None:
    solar = pd.read_parquet(WORK / "solar_hourly_scores.parquet")
    wam = pd.read_parquet(STORE / "wam_orbit/hourly_scores_input.parquet")
    eligible = wam.dropna(subset=["model"])
    if not (
        eligible.cycle.le(eligible.published)
        & eligible.published.le(eligible.issue_time)
        & (eligible.target_time - eligible.cycle).le(pd.Timedelta(hours=48))
    ).all():
        raise ValueError("Invalid WAM issue time, availability or forecast horizon")
    jb = pd.concat(
        [pd.read_parquet(WORK / f"density_hourly_{y}.parquet") for y in YEARS]
    )
    keys = ["target_time", "issue_time"]
    jb = jb.merge(
        wam[[*keys, "model"]],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not jb._merge.eq("both").all() or len(wam) != len(jb):
        raise ValueError("Different WAM and GRACE-FO verification keys")
    density = scores(
        "atmos", jb.rename(columns={"jb2008": "prediction", "model": "noaa"})
    )
    result = pd.concat([solar, density], ignore_index=True)
    validate(result)
    result.sort_values(["target", "year", "lead_hours"]).to_csv(
        OUT / "curves.csv", index=False, float_format="%.10g"
    )


def validate(result: pd.DataFrame) -> None:
    """Check all head, sample-size and unit conventions against the original score tables."""
    for target, filename, paired in [
        ("f107", "f107", True),
        ("atmos", "density", True),
        ("dtc", "dtc_driver", False),
    ]:
        actual = result.loc[result.target.eq(target)].set_index(["year", "lead_hours"])
        own = pd.read_csv(OUT / f"{filename}_scores.csv").set_index(
            ["year", "lead_hours"]
        )
        own = own.loc[own.index.isin(actual.index)]
        np.testing.assert_array_equal(actual.loc[own.index, "argus_n"], own.n)
        np.testing.assert_allclose(
            actual.loc[own.index, "argus"],
            own.mae_kelvin if target == "dtc" else own.mae,
            rtol=1e-6,
            atol=0.0,
        )
        if paired:
            peer = pd.read_csv(OUT / f"{filename}_paired.csv").set_index(
                ["year", "lead_hours"]
            )
            peer = peer.loc[peer.index.isin(actual.index)]
            np.testing.assert_array_equal(actual.loc[peer.index, "paired_n"], peer.n)
            for column, reference in [
                ("argus_paired", "argus_mae"),
                ("noaa_paired", "noaa_mae"),
            ]:
                np.testing.assert_allclose(
                    actual.loc[peer.index, column],
                    peer[reference],
                    rtol=1e-6,
                    atol=0.0,
                    equal_nan=True,
                )
    expected = {
        "f107": HOURLY,
        "dtc": HOURLY,
        "atmos": tuple(range(1, 49)),
        **dict.fromkeys(("s10", "m10", "y10"), (24, 48, 72, 96)),
    }
    for (target, year), part in result.groupby(["target", "year"]):
        if tuple(sorted(part.lead_hours)) != expected[target] or year not in YEARS:
            raise ValueError(f"Incorrect horizon grid for {target}, {year}")
    if len(result) != len(YEARS) * sum(map(len, expected.values())):
        raise ValueError("Incomplete year or variable in solar curves")


def solar_scores() -> None:
    f107 = scores("f107", f107_forecasts())
    d = scores("dtc", dtc_forecasts(HOURLY).assign(noaa=np.nan))
    indices = pd.read_csv(OUT / "index_scores.csv").rename(
        columns={"n": "argus_n", "mae": "argus"}
    )
    indices = indices.assign(paired_n=0, argus_paired=np.nan, noaa_paired=np.nan)
    pd.concat([f107, d, indices[f107.columns]], ignore_index=True).to_parquet(
        WORK / "solar_hourly_scores.parquet", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["solar", "density", "combine"])
    stage = parser.parse_args().stage
    if stage == "density":
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(density_year, YEARS))
    elif stage == "solar":
        solar_scores()
    else:
        combine()
