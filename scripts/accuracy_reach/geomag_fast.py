"""Independent annual replays of the registered first-trigger Kp/ap tree and hourly fallback."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from forecast_core.inference.geomagnetic.ordinal import OrdinalGeomagneticForecaster

from notebooks.workflows.revalidation import cme_l1_kp_fast_features as inputs
from notebooks.workflows.revalidation import cme_l1_kp_fast_model as training
from notebooks.workflows.revalidation import cme_onset_geomag as native
from notebooks.workflows.revalidation.cme_l1_kp_fast_metrics import load_test_reference
from notebooks.workflows.revalidation.cme_l1_update_reference import (
    GENERATION_DELAY,
    SCHEDULE_OFFSET,
    predict_ordinal,
)

from . import geomag_l1_archive as extended
from .geomag_hourly import test_archive
from .geomag_ordinal import GFZ, REPORT, ROOT, STORE, recipe
from .geomag_scores import pair_noaa, paired_rows

FEATURES = training.OUTPUT / "features.parquet"
HOUR = pd.Timedelta(hours=1)


def scheduled(part: pd.DataFrame, year: int) -> pd.DataFrame:
    if year == 2026:
        sealed = training.unique_targets(
            load_test_reference().query("delay_minutes == 15 and update_minutes == 0")
        ).drop(columns=["kp", "ap"], errors="ignore")
        part = part[part.issue_time.ge("2026-07-01")]
        if part.empty:
            return sealed
        model = OrdinalGeomagneticForecaster(
            json.loads(
                (ROOT / "configs/models/geomagnetic-ordinal-v1.json").read_text()
            )
        )
        source = extended.DIRECTORY
        gfz_path = GFZ
        hourly = test_archive(year)[0].dst
    else:
        fit = recipe(year).DIR
        bundle = json.loads((fit / "freeze.json").read_text())
        bundle["model_text"] = (fit / "model.txt").read_text()
        model = OrdinalGeomagneticForecaster(bundle)
        source = training.OUTPUT / f"archive/{year}"
        gfz_path = training.OUTPUT / "archive/gfz_kp_ap.txt"
        hourly = (
            pd.concat(
                [
                    pd.read_parquet(
                        ROOT / f"data/clean/omni_hourly/omni_{y}.parquet",
                        columns=["issue_time", "dst"],
                    )
                    for y in (year - 1, year)
                ]
            )
            .set_index("issue_time")
            .dst.sort_index()
        )
    wind = native.read_native(source / "native_hourly.parquet")
    gfz = native.read_gfz(
        gfz_path,
        pd.Timestamp(f"{year - 1}-11-01", tz="UTC"),
        pd.Timestamp(f"{year + 1}-01-01", tz="UTC"),
    )
    groups = (part.issue_time - SCHEDULE_OFFSET - GENERATION_DELAY).dt.floor("h")
    frames = []
    for issue, p in part.groupby(groups):
        cutoff = issue + SCHEDULE_OFFSET
        assert (cutoff + GENERATION_DELAY <= p.issue_time).all()
        forecasts, _ = predict_ordinal(
            model, gfz, wind, hourly, issue, cutoff, pd.Timedelta(minutes=15)
        )
        kp, ap = forecasts
        ref = (
            p[training.KEY]
            .merge(kp[["valid_time", "p_ge_4", "p_ge_5", "p_ge_6"]], on="valid_time")
            .merge(ap[["valid_time", "q10", "q50", "q90"]], on="valid_time")
        )
        frames.append(
            ref.rename(
                columns={
                    k: f"{training.CURRENT}_kp_{k}"
                    for k in ("p_ge_4", "p_ge_5", "p_ge_6")
                }
                | {k: f"{training.CURRENT}_ap_{k}" for k in ("q10", "q50", "q90")}
            )
        )
    if year == 2026:
        frames.append(sealed)
    return pd.concat(frames, ignore_index=True)


def period(frame: pd.DataFrame, first: str, end: str) -> pd.DataFrame:
    return frame.loc[
        (frame.issue_time >= pd.Timestamp(first, tz="UTC"))
        & (frame.valid_time + 3 * HOUR <= pd.Timestamp(end, tz="UTC"))
    ].copy()


def run() -> None:
    manifest = json.loads((training.OUTPUT / "evaluation/manifest.json").read_text())
    assert (
        hashlib.sha256(FEATURES.read_bytes()).hexdigest()
        == manifest["sources_sha256"]["features.parquet"]
    )
    rows = (
        pd.read_parquet(FEATURES)
        .query("delay_minutes == 15 and update_minutes == 0")
        .dropna(subset=["kp", "ap"])
    )
    wind, triggers, _ = inputs.read_inputs(extended.DIRECTORY)
    triggers = triggers[triggers.trigger_time.ge("2026-07-01")]
    gfz = native.read_gfz(GFZ, pd.Timestamp("2026-06-01", tz="UTC"), extended.END)
    dst = test_archive(2026)[0].dst.dropna()
    with (
        patch.object(inputs, "TEST_END", extended.END),
        patch.object(inputs, "DELAYS", (15,)),
    ):
        new = inputs.build(wind, triggers, gfz, dst, [0])
    new = new[new.valid_time.add(3 * HOUR).le(extended.END)].dropna(subset=["kp", "ap"])
    new[list(inputs.FEATURES)] = new[list(inputs.FEATURES)].astype("float32")
    rows = pd.concat([rows, new], ignore_index=True)
    assert (
        rows.wind_known_through.dropna()
        <= rows.loc[rows.wind_known_through.notna(), "issue_time"]
        - pd.Timedelta(minutes=15)
    ).all()
    assert (rows.valid_time >= rows.issue_time).all() and (
        rows.valid_time + 3 * HOUR <= rows.issue_time + 6 * HOUR
    ).all()
    rows = training.unique_targets(rows)
    targets = pd.read_parquet(STORE / "noaa_targets.parquet")
    release = json.loads(
        (ROOT / "configs/models/geomagnetic-fast-l1-v1.json").read_text()
    )
    counts = []
    stats = []
    for year in (2024, 2025, 2026):
        start = f"{year}-01-01"
        test = period(rows, start, f"{year + 1}-01-01")
        ref = scheduled(test, year)
        test = training.merge_reference(test, ref)
        tr = period(rows, "2017-01-01", f"{year - 1}-01-01").query("features_ready")
        cal = period(rows, f"{year - 1}-01-01", f"{year - 1}-07-01").query(
            "features_ready"
        )
        if year == 2026:
            freeze = json.loads((training.OUTPUT / "evaluation/model.json").read_text())
            assert all(release[k] == v for k, v in freeze.items())
            model = release
        else:
            cols = [
                col
                for col in sorted(rows.columns)
                if col.startswith("x_")
                and col != "x_update_minutes"
                and tr[col].nunique() > 1
            ]
            model = training.calibrate(
                training.fit_model("tree_ordinal", tr, cols), cal
            )
            (STORE / f"fast_kp_{year}_model.json").write_text(json.dumps(model))
        fast = training.with_forecast(test.reset_index(drop=True), model, training.FAST)
        levels = recipe(year).AP_LEVELS
        for k in (4, 5, 6):
            fast[f"p{k}"] = fast[f"fast_l1_kp_p_ge_{k}"]
        fast.rename(
            columns={f"fast_l1_ap_q{q}": f"q{q}" for q in (10, 50, 90)}, inplace=True
        )
        fast["median"] = np.searchsorted(levels, fast.q50) / 3
        fast["kp"] = np.rint(3 * fast.kp) / 3
        fast["lead_minutes_start"] = (
            fast.valid_time - fast.issue_time
        ).dt.total_seconds() / 60
        fast["lead_minutes_end"] = fast.lead_minutes_start + 180
        fast.to_parquet(STORE / f"fast_kp_{year}.parquet", index=False)
        paired = pair_noaa(fast, targets)
        for h, intervals in [
            ("native_end_le6h", fast),
            *[
                (f"exact_start_{h}h", fast[fast.lead_minutes_start.eq(60 * h)])
                for h in (1, 3)
            ],
        ]:
            n_orig = len(intervals)
            if n_orig == 0:
                continue
            swpc = paired[paired.valid_time.isin(intervals.valid_time)]
            counts.append(
                {
                    "test_year": year,
                    "horizon": h,
                    "first_issue": intervals.issue_time.min(),
                    "last_issue": intervals.issue_time.max(),
                    "n_trained": len(tr),
                    "n_calibrated": len(cal),
                    "n": n_orig,
                    "fast_n": intervals.features_ready.sum(),
                    "n_with_noaa": len(swpc),
                    "first_target": intervals.valid_time.min(),
                    "last_target": intervals.valid_time.max(),
                    "start_min": intervals.lead_minutes_start.min(),
                    "start_max": intervals.lead_minutes_start.max(),
                    "end_min": intervals.lead_minutes_end.min(),
                    "end_max": intervals.lead_minutes_end.max(),
                }
            )
            for variable in ("kp", "ap"):
                if len(swpc):
                    stats.extend(
                        dict(
                            test_year=year,
                            horizon=h,
                            target=variable,
                            cohort="paired_swpc",
                            n=len(swpc),
                            **r,
                        )
                        for r in paired_rows(swpc, variable, "noaa_" + variable)
                    )
                field = "median" if variable == "kp" else "q50"
                solo = {"mae": (intervals[field] - intervals[variable]).abs().mean()}
                if variable == "kp":
                    solo.update(
                        {
                            f"brier_ge{k}": np.square(
                                intervals[f"p{k}"] - intervals.kp.ge(k)
                            ).mean()
                            for k in (4, 5, 6)
                        }
                    )
                for name, val in solo.items():
                    stats.append(
                        {
                            "test_year": year,
                            "horizon": h,
                            "target": variable,
                            "cohort": "all",
                            "n": len(intervals),
                            "metric": name,
                            "argus": val,
                        }
                    )
    pd.DataFrame(counts).to_csv(REPORT / "fast_coverage.csv", index=False)
    pd.DataFrame(stats).to_csv(
        REPORT / "fast_scores.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    run()
