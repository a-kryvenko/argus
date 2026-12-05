"""Validate archived pair keys, fold chronology, quantiles and serving parity."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import joblib
import numpy as np
import pandas as pd
from solar_common import ROOT, WORK, STORE, OUT, HOURS
from forecast_core.inference.radiation.daily import (
    DailyS10QuantileFS,
    DailyM10QuantileFS,
    DailyY10QuantileFS,
)


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def run() -> None:
    sourcefiles = [
        STORE / name
        for name in [
            "SOLFSMY.TXT",
            "DTCFILE.TXT",
            "SW-All.csv",
            "sources.json",
            "dtc_source.json",
            "weekly/issue_times.json",
            "fortyfive/sources.json",
            "gracefo/sources.json",
            "wam_orbit/scores_input.parquet",
            "goes_2026/sources.json",
            "goes_2026/goes.parquet",
        ]
    ]
    sourcefiles += [
        *sorted((STORE / "gracefo").glob("esa_index*")),
        *sorted((STORE / "goes_2026").glob("*.nc")),
    ]
    sourcefiles += [
        ROOT / f"data/mnt/raw/goes/goes_{suffix}.parquet"
        for suffix in ("2010_2024", "2025")
    ]
    raw = ROOT / "data/mnt/raw/goes/archive"
    sourcefiles.extend(sorted(raw.glob("sci_euvs-l2-avg1m_g*_y202[45]_*.nc")))
    sourcefiles.extend(
        sorted(raw.glob(f"sci_xrsf-l2-bkd1d_g{sat}_*.nc"))[-1] for sat in (18, 16)
    )
    sourcefiles += [
        ROOT / f"data/clean/omni_hourly/omni_{y}.parquet" for y in (2023, 2024, 2025)
    ]
    sourcefiles.append(ROOT / "data/mnt/accuracy_reach/plasma/omni2_2026.dat.gz")
    for key in (
        "f107_predictions",
        "index_predictions",
        "density_predictions",
        "density_paired",
        "dtc_diagnostic",
    ):
        sourcefiles.append(WORK / f"{key}.parquet")
    pd.DataFrame(
        [
            dict(
                path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=digest(p)
            )
            for p in sourcefiles
        ]
    ).to_csv(OUT / "sources.csv", index=False)
    for family in ("f107", "index"):
        f = pd.read_parquet(WORK / f"{family}_predictions.parquet")
        assert (f.issue_time.dt.year == f.year).all() and (
            f.valid_time.dt.year == f.year
        ).all()
        assert (
            f.valid_time == f.issue_time + pd.to_timedelta(f.lead_hours, unit="h")
        ).all()
        assert not f.duplicated(["target", "year", "valid_time", "lead_hours"]).any()
        assert (f.q10 <= f.q50).all() and (f.q50 <= f.q90).all()
        if family == "f107":
            paired = f.dropna(subset=["noaa"])
            assert (paired.noaa_issue <= paired.issue_time).all()
            continue
        for (target, year), p in f.groupby(["target", "year"]):
            drivers = pd.read_parquet(WORK / f"index_inputs_{year}.parquet")[target]
            np.testing.assert_array_equal(
                p.latest, drivers.reindex(p.issue_time - pd.Timedelta(days=2))
            )
            bundle = joblib.load(WORK / f"{target}_{year}.joblib")
            cls = {
                "s10": DailyS10QuantileFS,
                "m10": DailyM10QuantileFS,
                "y10": DailyY10QuantileFS,
            }[target]
            model = cls(bundle)
            complete = p.groupby("issue_time").size()
            issue = complete[complete == 4].index[len(complete[complete == 4]) // 2]
            recent = drivers.loc[
                issue - pd.Timedelta(days=32) : issue - pd.Timedelta(days=2)
            ].dropna()
            inputs = SimpleNamespace(
                as_of=issue,
                measurements=[
                    SimpleNamespace(
                        metric=target,
                        observed_at=day + pd.Timedelta(hours=12),
                        available_at=day + pd.Timedelta(days=2),
                        value=value,
                    )
                    for day, value in recent.items()
                ],
            )
            service = (
                model.forecast_snapshot(inputs, issue_time=issue)
                .query("lead_hours<=96")
                .sort_values("lead_hours")
            )
            np.testing.assert_allclose(
                service[[target + "_q10", target + "_q50", target + "_q90"]],
                p.loc[p.issue_time.eq(issue)].sort_values("lead_hours")[
                    ["q10", "q50", "q90"]
                ],
                rtol=1e-12,
            )
    fits = pd.read_csv(
        OUT / "index_fits.csv",
        parse_dates=[
            "last_calibration_available",
            "last_test_input_day",
            "last_test_reference",
        ],
    )
    assert (fits.last_calibration_available.dt.year < fits.year).all() and (
        fits.last_test_reference.dt.year == fits.year
    ).all()
    orb = pd.read_parquet(WORK / "density_paired.parquet")
    w = pd.read_parquet(STORE / "wam_orbit/scores_input.parquet")
    assert ((orb.valid_time - orb.target_time).abs() <= pd.Timedelta(seconds=5)).all()
    match = orb.dropna(subset=["model"])
    assert (match.published <= match.issue_time).all() and (
        match.target_time - match.cycle <= pd.Timedelta(hours=48)
    ).all()
    assert (
        set(orb.lead_hours) == set(HOURS) and (orb.issue_time.dt.year == orb.year).all()
    )
    assert not w.duplicated(["target_time", "issue_time"]).any()
    same = orb.merge(w, on=["target_time", "issue_time"], suffixes=("_argus", "_noaa"))
    np.testing.assert_array_equal(same.truth_argus, same.truth_noaa)
    from solar_atmosphere import (
        measurements,
        published_background,
        jb_geometry,
        jb_evaluate,
    )
    from forecast_core.models.jb2008_drivers import prepare_snapshot

    for year, subset in orb.dropna(subset=["jb2008"]).groupby("year"):
        row = subset.iloc[[len(subset) // 2]]
        issue = row.issue_time.iloc[0]
        inputs = pd.concat(
            [measurements(year), published_background(year)], ignore_index=True
        )
        available = inputs.loc[
            inputs.available_at.le(issue)
            & inputs.observed_at.between(issue - pd.Timedelta(days=90), issue)
        ]
        state = prepare_snapshot(available, issue)
        assert len(state.background_mean_observed_at) == 4
        density = jb_evaluate(jb_geometry(row)[0], state.values)
        np.testing.assert_allclose(density, row.jb2008.iloc[0], rtol=1e-11, atol=0)
    print(
        "Chronology, unique pair keys, GOES feature parity, 9 serving models, quantile ordering, published JB2008 backgrounds and orbit checks passed."
    )


if __name__ == "__main__":
    run()
