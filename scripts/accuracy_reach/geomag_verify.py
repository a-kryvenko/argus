"""Verify archived inputs, fold cutoffs and sampled parity with registered 2026 forecast adapters."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from forecast_core.inference.geomagnetic.ordinal import OrdinalGeomagneticForecaster
from forecast_core.inference.geomagnetic.quantiles import predict_revalidated_quantiles
from forecast_core.inference.imf.features import build_imf_features
from forecast_core.inference.imf.probabilities import predict_calibrated_probabilities
from prophet.services.generation.fast_l1_model import FastL1GeomagneticForecaster

from notebooks.lib.artifacts.integrity import digest
from notebooks.workflows.revalidation.cme_onset_geomag import read_gfz

from .geomag_hourly import OMNI_LATE, test_archive
from .geomag_l1_archive import load_streams
from .geomag_ordinal import (
    FROZEN,
    GFZ,
    REPORT,
    ROOT,
    STORE,
    bounds,
    check_development_sources,
    recipe,
)
from .geomag_scores import BULLETINS


def fast_adapter_parity(latest_dst: pd.Series) -> dict:
    model = FastL1GeomagneticForecaster(
        json.loads((ROOT / "configs/models/geomagnetic-fast-l1-v1.json").read_text())
    )
    streams, _, start, end, _ = load_streams()
    wind = pd.concat(
        [streams["mag"][["bt", "bx", "by", "bz"]], streams["plasma"][["v", "n"]]],
        axis=1,
    ).sort_index()
    wind["received_at"] = wind.index + pd.Timedelta(minutes=16)
    wind["plasma_speed"] = wind.v
    wind["plasma_received_at"] = wind.received_at
    updated_kp = read_gfz(GFZ, start - pd.Timedelta(days=1), end).kp
    first_half_kp = read_gfz(
        ROOT / "data/experiments/cme-l1-kp-trained-2026-11-26/archive/gfz_kp_ap.txt",
        start - pd.Timedelta(days=1),
        end,
    ).kp
    first_half_dst = (
        pd.read_parquet(ROOT / "data/clean/omni_hourly/omni_2026.parquet")
        .set_index("issue_time")
        .dst
    )
    cases = pd.read_parquet(STORE / "fast_kp_2026.parquet")
    errors = []
    for r in cases.itertuples():
        kp, dst = (
            (updated_kp, latest_dst)
            if r.issue_time.month >= 7
            else (first_half_kp, first_half_dst)
        )
        prediction = model.forecast_frames(
            wind.loc[r.issue_time - pd.Timedelta(hours=4) : r.issue_time],
            kp,
            dst,
            issue_time=r.issue_time,
        )
        assert (prediction is not None) == r.features_ready
        if prediction is None:
            continue
        actual = np.r_[
            prediction.kp.set_index("valid_time").loc[r.valid_time].to_numpy(),
            prediction.ap.set_index("valid_time").loc[r.valid_time].to_numpy(),
        ]
        errors.append(np.abs(actual - [r.p4, r.p5, r.p6, r.q10, r.q50, r.q90]).max())
    assert max(errors) < 1e-10
    return {
        "n": len(errors),
        "fallback": len(cases) - len(errors),
        "max_absolute_difference": float(max(errors)),
    }


def development_counts() -> None:
    records = []
    for year in (2024, 2025, 2026):
        raw, prior = test_archive(year - 1)
        wind, labels = build_imf_features(raw)
        native = raw.kp.resample("3h").first()
        ordinal = recipe(year)
        for role, stride in [("train", 12), ("selection", 6), ("calibration", 3)]:
            part = ordinal.pairs(native, role, ordinal.HORIZONS, stride)
            records.append(
                {
                    "test_year": year,
                    "target": "kp/ap",
                    "role": role,
                    "issue_target_pairs": len(part),
                    "unique_targets": part.valid_time.nunique(),
                    "first_issue": part.issue_time.min(),
                    "last_label_end": part.valid_time.max() + pd.Timedelta(hours=3),
                }
            )
            start, end = bounds(year, role)
            times = pd.date_range(
                start, end, freq="6h" if role == "train" else "h", inclusive="left"
            )
            for target in ("dst", "bt", "bs"):
                shards = []
                for path in STORE.glob(f"{target}_fit_2024_*.joblib"):
                    lo, hi = map(int, path.stem.split("_")[-2:])
                    shards.extend(range(lo, hi + 1))
                if year == 2026 and target == "dst":
                    # The 2026 pre-existing release trained every head in its 120 h product.
                    shards = list(range(1, 121))
                truth = raw.dst if target == "dst" else labels[f"target_{target}"]
                historical = prior.dst if target == "dst" else wind[target]
                good = truth.reindex(times).notna().to_numpy()
                first = []
                kept = []
                for h in sorted(set(shards)):
                    issues = times - pd.Timedelta(hours=h)
                    valid = (
                        good
                        & (issues >= start)
                        & historical.reindex(issues).notna().to_numpy()
                    )
                    first.append(issues[valid].min())
                    kept.append(times[valid].asi8)
                nt = np.concatenate(kept)
                records.append(
                    {
                        "test_year": year,
                        "target": target,
                        "role": role,
                        "issue_target_pairs": len(nt),
                        "unique_targets": len(np.unique(nt)),
                        "first_issue": min(first),
                        "last_label_end": pd.DatetimeIndex(
                            np.concatenate(kept), tz="UTC"
                        ).max()
                        + pd.Timedelta(hours=1),
                    }
                )
    pd.DataFrame(records).to_csv(REPORT / "development.csv", index=False)


def verify() -> None:
    files = [
        OMNI_LATE,
        GFZ,
        BULLETINS / "manifest.json",
        FROZEN / "argus-ordinal-kpap.py",
        ROOT / "configs/models/geomagnetic-ordinal-v1.json",
        ROOT / "configs/models/geomagnetic-fast-l1-v1.json",
        ROOT / "data/experiments/cme-l1-kp-trained-2026-11-26/features.parquet",
        ROOT / "data/experiments/cme-l1-kp-trained-2026-11-26/features_manifest.json",
        ROOT / "data/experiments/cme-l1-kp-trained-2026-11-26/evaluation/manifest.json",
        ROOT / "data/experiments/ambient-cme-speed-2026-11-26/phase_manifest.json",
        ROOT / "data/mnt/accuracy_reach/enlil/hourly.parquet",
    ]
    files.append(ROOT / "data/mnt/accuracy_reach/geomag/l1_2026/manifest.json")
    for y in range(2010, 2026):
        files.append(ROOT / f"data/clean/omni_hourly/omni_{y}.parquet")
    for year in (2024, 2025, 2026):
        for target in ("ordinal", "dst", "bt", "bs", "fast_kp"):
            path = STORE / f"{target}_{year}.parquet"
            files.append(path)
            frame = pd.read_parquet(path)
            delta = pd.Timedelta(hours=3 if target in ("ordinal", "fast_kp") else 1)
            start, end = bounds(year, "test")
            assert (frame.valid_time + delta <= end).all() and (
                frame.issue_time >= start
            ).all()
            assert (frame.issue_time <= frame.valid_time).all()
            assert not frame.duplicated(["issue_time", "valid_time"]).any()
        fit = recipe(year).DIR
        files.extend([fit / "freeze.json", fit / "model.txt"])
        meta = json.loads((fit / "freeze.json").read_text())
        assert digest(fit / "model.txt") == meta["model_sha256"]
        check_development_sources(meta, year)
    for path in sorted(STORE.glob("*_fit_*.joblib")):
        files.append(path)
        target, _, year, _lo, _hi = path.stem.split("_")
        ranges = joblib.load(path)["fit_ranges"]
        for role, (first, last) in ranges.items():
            start, end = bounds(int(year), role)
            assert start <= pd.Timestamp(first) <= pd.Timestamp(last) <= end
    files.extend(STORE.glob("fast_kp_*_model.json"))
    files.extend(Path(__file__).parent.glob("geomag*.py"))
    sources = ROOT / "data/revalidation/argus-revalidation-2026-v1"
    raw, prior = test_archive(2026)
    development_counts()
    parity = {"fast_kp_ap": fast_adapter_parity(raw.dst)}
    for target in ("dst", "bt", "bs"):
        release = (
            "2026-10-15-ap-dst-release-v1"
            if target == "dst"
            else "2026-10-15-imf-release-v1"
        )
        status = ROOT / "data/revalidation/frozen" / release / "status.json"
        files.append(status)
        approved = json.loads(status.read_text())["models"][target]
        weights = ROOT / "data/models" / (approved["model"] + ".joblib")
        files.append(weights)
        assert digest(weights) == approved["sha256"]
        train = sources / (
            "dst_quantile" if target == "dst" else f"imf-2026-10-15-v2/{target}"
        )
        files.extend([train / "training.json", train / "protocol.json"])
        for name, sha in json.loads((train / "training.json").read_text())[
            "sources"
        ].items():
            if name.endswith(".parquet"):
                assert (
                    Path(name).stem.startswith("omni_")
                    and int(Path(name).stem[-4:]) <= 2025
                )
                assert digest(ROOT / name) == sha
        frozen = joblib.load(weights)
        cases = (
            pd.read_parquet(STORE / f"{target}_2026.parquet")
            .groupby("lead_hours")
            .sample(n=64, random_state=42)
            .reset_index(drop=True)
        )
        features = prior if target == "dst" else build_imf_features(raw)[0]
        columns = frozen["feature_columns"] if target == "dst" else frozen["columns"]
        inputs = features.reindex(cases.issue_time).reset_index(drop=True).copy()
        inputs["lead_hours"] = cases.lead_hours.to_numpy()
        if target == "dst":
            score = predict_revalidated_quantiles(frozen, inputs[columns])
            fields = ["q10", "q50", "q90"]
        else:
            score = predict_calibrated_probabilities(frozen, inputs[columns])
            fields = ["p5", "p10", "p15"]
        diff = np.abs(cases[fields].to_numpy() - score)
        assert diff.max() < 1e-10
        parity[target] = {"n": len(cases), "max_absolute_difference": float(diff.max())}
    ordinal = OrdinalGeomagneticForecaster(
        json.loads((ROOT / "configs/models/geomagnetic-ordinal-v1.json").read_text())
    )
    cases = (
        pd.read_parquet(STORE / "ordinal_2026.parquet")
        .groupby("lead_hours")
        .sample(n=12, random_state=42)
    )
    errors = []
    for row in cases.itertuples():
        frame = ordinal.forecast_frames(
            raw.loc[row.issue_time - pd.Timedelta(days=30) : row.issue_time, ["kp"]],
            prior.loc[row.issue_time - pd.Timedelta(days=7) : row.issue_time],
            issue_time=row.issue_time,
        )
        found = list(
            frame["kp_threshold"]
            .loc[
                frame["kp_threshold"].valid_time.eq(row.valid_time),
                ["p_kp_ge_4", "p_kp_ge_5", "p_kp_ge_6"],
            ]
            .iloc[0]
        )
        found.extend(
            frame["ap_quantile"]
            .loc[
                frame["ap_quantile"].valid_time.eq(row.valid_time),
                ["ap_q10", "ap_q50", "ap_q90"],
            ]
            .iloc[0]
        )
        errors.append(
            np.max(
                np.abs(
                    np.array(found)
                    - [row.p4, row.p5, row.p6, row.q10, row.q50, row.q90]
                )
            )
        )
    assert max(errors) < 1e-10
    parity["ordinal"] = {"n": len(cases), "max_absolute_difference": max(errors)}
    meta = {
        "as_of_exclusive": "2026-12-05T00:00:00Z",
        "test_years": [2024, 2025, 2026],
        "sources": {
            "omni": "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2026.dat",
            "gfz": "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt",
            "swpc": "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast/",
            "iswa": "https://iswa.gsfc.nasa.gov/iswa_data_tree/index/geomagnetic/Forecast_Kp/NOAA-SWPC-3-day/",
        },
        "sampled_registered_2026_parity": parity,
        "sha256": {
            str(path.relative_to(ROOT)): digest(path) for path in sorted(set(files))
        },
    }
    (REPORT / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    verify()
