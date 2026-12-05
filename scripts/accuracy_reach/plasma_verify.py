"""Verify the 2026 vector replay against registered inference; seal plasma input provenance."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from forecast_core.inference.plasma.density.recent import RecentPlasmaDensityQuantileFS
from forecast_core.inference.plasma.speed.dlinear_proswin import ProswinBlendForecaster
from forecast_core.inference.plasma.temperature.proswin import (
    TemperatureProswinForecaster,
)

from . import plasma_dlinear
from .plasma import (
    CLOCK,
    DENSITY_RELEASE,
    ISSUED,
    SHADOW,
    SPEED_RELEASE,
    TEMP_RELEASE,
    archived_wind,
)
from .plasma_compare import ENLIL
from .plasma_data import (
    AS_OF,
    EXTENDED,
    HOUR,
    LEADS,
    OUT,
    PROSWIN,
    RAW,
    ROOT,
    STORE,
    digest,
    interval,
    jan,
    observations,
)


def verify() -> None:
    raw = observations()
    history = raw.rename_axis("issue_time").reset_index()
    history.issue_time += HOUR
    v_serv = ProswinBlendForecaster(joblib.load(SPEED_RELEASE))
    n_serv = RecentPlasmaDensityQuantileFS(json.loads(DENSITY_RELEASE.read_text()))
    t_serv = TemperatureProswinForecaster(joblib.load(TEMP_RELEASE))
    records = archived_wind()
    tables = {
        t: pd.read_parquet(STORE / f"{t}_2026.parquet").dropna(subset=["q50"])
        for t in "vnt"
    }
    mid = tables["v"].loc[tables["v"].lead_hours.eq(24)]
    fits = {
        k: v.loc[v.lead_hours.eq(24) & v["mode"].ne("missing")].issue_time
        for k, v in tables.items()
    }
    common = set(fits["n"]).intersection(fits["t"])
    mids = mid.loc[mid.issue_time.isin(common)]
    checks = []
    for tag, group in mids.groupby("mode"):
        for issue in group.iloc[
            [len(group) // 4, len(group) // 2, 3 * len(group) // 4]
        ].issue_time:
            h = history.loc[history.issue_time.between(issue - 1500 * HOUR, issue)]
            hs = {t: h[["issue_time", t]] for t in "vnt"}
            preds = [
                dict(
                    valid_time=r.valid_time,
                    image_slot=r.valid_time - 96 * HOUR,
                    available_at=r.available,
                    value=r.value,
                    model_version="proswin-fold1-nrt-v1",
                )
                for r in records.loc[
                    records.valid_time.between(issue + HOUR, issue + 96 * HOUR)
                    & records.available.le(issue)
                ].itertuples()
            ]
            results = {
                "v": v_serv.frame(issue, hs["v"], preds),
                "n": n_serv.frame(issue, hs["n"]),
                "t": t_serv.frame(issue, hs),
            }
            for variable, actual in results.items():
                cohort = (
                    tables[variable]
                    .loc[tables[variable].issue_time.eq(issue)]
                    .set_index("lead_hours")
                    .loc[list(LEADS)]
                )
                actual = actual.set_index("lead_hours").loc[list(LEADS)]
                truth = raw[variable].reindex(cohort.valid_time).to_numpy()
                np.testing.assert_array_equal(cohort.truth, truth)
                fields = ["q10", "q50", "q90"]
                ck = list(fields)
                rk = [f"{variable}_{k}" for k in fields]
                if variable == "v":
                    for k in (450, 500, 600):
                        ck.append(f"p{k}")
                        rk.append(f"p_v_ge_{k}")
                np.testing.assert_allclose(
                    cohort[ck].to_numpy(), actual[rk].to_numpy(), rtol=1e-8, atol=1e-5
                )
                checks.append(
                    {
                        "issue": issue.isoformat(),
                        "v_mode_at_24": tag,
                        "target": variable,
                        "leads": len(cohort),
                        "max_abs_error": float(
                            np.max(
                                np.abs(cohort[ck].to_numpy() - actual[rk].to_numpy())
                            )
                        ),
                    }
                )
    if set(mids["mode"]) != {"issued", "reconstructed", "fallback"}:
        raise ValueError("Missing speed branch coverage")
    dlinear = ROOT / "data/models/argus-plasma-speed-dlinear-2026-v2.joblib"
    standalone = joblib.load(dlinear)
    inner = joblib.load(SPEED_RELEASE)["feature_models"]["dlinear_v"]["bundle"]
    for name in ["weights", "bias"]:
        np.testing.assert_array_equal(standalone[name], inner[name])
    if standalone["settings"] != inner["settings"]:
        raise ValueError("DLinear normalizers differ")
    controls = []
    for year in (2024, 2025, 2026):
        frame = pd.read_parquet(STORE / f"v_{year}.parquet")
        for lead, part in frame.groupby("lead_hours"):
            part = part.dropna(subset=["truth", "q50"]).copy()
            part["base"] = plasma_dlinear.forecast(
                raw.v, year, pd.DatetimeIndex(part.issue_time), lead
            )
            if not np.allclose(
                part.loc[part["mode"].eq("fallback"), "q50"],
                part.loc[part["mode"].eq("fallback"), "base"],
            ):
                raise ValueError("Speed fallback differs from unblended DLinear")
            for name, m in [
                ("all", np.ones(len(part), bool)),
                ("native_available", part["mode"].ne("fallback")),
                ("issued", part["mode"].eq("issued")),
            ]:
                g = part.loc[m]
                a = g.q50.sub(g.truth).abs()
                b = g.base.sub(g.truth).abs()
                lo, hi, blocks = interval(
                    a - b, (g.valid_time - jan(year)) // (7 * 24 * HOUR)
                )
                controls.append(
                    dict(
                        year=year,
                        lead_hours=lead,
                        cohort=name,
                        n=len(g),
                        dlinear_mae=b.mean(),
                        blend_mae=a.mean(),
                        delta_mae=(a - b).mean(),
                        lo95=lo,
                        hi95=hi,
                        blocks=blocks,
                    )
                )
    pd.DataFrame(controls).to_csv(
        OUT / "speed_control.csv", index=False, float_format="%.9g"
    )
    inputs = [
        *sorted(RAW.glob("omni_20[12][0-9].parquet")),
        EXTENDED,
        PROSWIN,
        SHADOW,
        CLOCK,
        ISSUED,
        dlinear,
        SPEED_RELEASE,
        DENSITY_RELEASE,
        TEMP_RELEASE,
        *[
            ROOT / f"notebooks/workflows/revalidation/{name}.py"
            for name in ["temperature", "density_recent"]
        ],
        ROOT / "notebooks/workflows/solar_events/enlil_context_features.py",
        ROOT / "apps/prophet/src/prophet/services/generation/products.py",
        ROOT / "configs/models_registry.yaml",
    ]
    inputs = [p for p in inputs if p.parent != RAW or 2010 <= int(p.stem[-4:]) <= 2025]
    scores = pd.read_csv(OUT / "scores.csv")
    if len(scores) != 72 or scores.duplicated(["year", "target", "lead_hours"]).any():
        raise ValueError("Incomplete primary scores")
    files = [
        *STORE.glob("speed_dlinear_*.joblib"),
        *STORE.glob("density_*.json"),
        *STORE.glob("temp_*.txt"),
        *(STORE / f"{t}_{y}.parquet" for y in (2024, 2025, 2026) for t in "vnt"),
    ]
    folds = []
    for year in (2024, 2025, 2026):
        folds.append(
            dict(
                test=year,
                train_start="2011-01-01",
                base_train_end_exclusive=jan(year - 1).date().isoformat(),
                selection_start=jan(year - 1).date().isoformat(),
                selection_end_exclusive=f"{year - 1}-10-01",
                calibration_end_exclusive=jan(year).date().isoformat(),
                dlinear_selection="Jan–Sep for refits; 2026 retains the registered 2025 selection",
                raw_test_observed={
                    t: raw.loc[
                        (raw.index >= jan(year)) & (raw.index < jan(year + 1)), t
                    ]
                    .dropna()
                    .index.max()
                    .isoformat()
                    for t in "vnt"
                },
            )
        )
    (OUT / "provenance.json").write_text(
        json.dumps(
            {
                "analysis_cutoff_exclusive": AS_OF.isoformat(),
                "truth": "NASA OMNI2 hourly space-shifted near-Earth speed, proton density, proton temperature. UTC stamps start hours; labels available at end. Revised historical hourly inputs assumed usable at close.",
                "omni2_2026_url": "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2026.dat",
                "frozen_2026_parity": checks,
                "folds": folds,
                "files_sha256": {
                    str(p.relative_to(ROOT)): digest(p)
                    for p in sorted(set(inputs + files))
                },
            },
            indent=2,
        )
        + "\n"
    )


def verify_pairs() -> None:
    keys = ["year", "lead_hours", "regime"]
    own = pd.read_csv(OUT / "scores.csv")
    pairs = pd.read_csv(OUT / "paired.csv")
    corrected = pd.read_csv(OUT / "cme_paired.csv")
    events = pd.read_csv(OUT / "speed_thresholds_paired.csv")
    if (
        len(pairs) != 216
        or len(corrected) != 96
        or len(events) != 216
        or pairs.duplicated(keys + ["target"]).any()
        or corrected.duplicated(keys).any()
    ):
        raise ValueError("Incomplete year × lead × regime score grid")
    m = pairs.loc[pairs.target.eq("v")].merge(
        corrected, on=keys, validate="one_to_one", suffixes=["_regular", "_cme"]
    )
    np.testing.assert_array_equal(m.n_regular, m.n_cme)
    np.testing.assert_allclose(m.noaa_mae_regular, m.noaa_mae_cme)
    np.testing.assert_allclose(m.argus_mae, m.baseline_mae)
    np.testing.assert_allclose(m.mae - m.noaa_mae_cme, m.delta_mae_cme, atol=1e-6)
    p = pairs.loc[pairs.regime.eq("all")].merge(
        own,
        on=["year", "lead_hours", "target"],
        validate="one_to_one",
        suffixes=["_paired", "_own"],
    )
    if not (p.n_paired.gt(0) & p.n_paired.le(p.n_own)).all():
        raise ValueError("Invalid primary paired denominators")
    if (
        not corrected.lo95_brier_500.isna().eq(corrected.blocks.lt(6)).all()
        or not corrected.corrected_n.le(corrected.within_window).all()
    ):
        raise ValueError("Inconsistent coverage or uncertainty")
    metadata = json.loads((OUT / "noaa_provenance.json").read_text())
    if metadata["files"][str(ENLIL.relative_to(ROOT))] != digest(ENLIL):
        raise ValueError("NOAA archive changed since pairing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", action="store_true")
    if parser.parse_args().paired:
        verify_pairs()
    else:
        verify()
