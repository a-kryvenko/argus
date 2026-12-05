"""Rolling yearly GOES-mapped forecasts using the registered daily quantile recipe."""

import json
import sys
from dataclasses import asdict
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from solar_common import ROOT, WORK, STORE, OUT, STOP, summarize
from notebooks.lib.solar_calibration import _fit_calibration
from forecast_core.data_pipelines.solar_indices import (
    INDEX_FEATURE_COLUMNS,
    REQUIRED_GOES_COLUMNS,
    build_daily_goes_features,
)
from notebooks.workflows.revalidation.solar_forecast import FEATURES, LEADS, predict
from notebooks.lib.data_pipelines.spacewx_loader import _parse_spacewx_text

sys.path.insert(0, str(ROOT / "apps/clio/src"))
from clio.providers.goes_history import (
    read_euvs_archive,
    read_xrs_archive,
    join_archive_background,
    select_satellite_records,
)


def inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = _parse_spacewx_text((STORE / "SOLFSMY.TXT").read_text()).set_index(
        "timestamp"
    )
    ref.index = ref.index.floor("D")
    for i, name in enumerate(("f10", "s10", "m10", "y10")):
        flag = ref.source.astype(str).str.zfill(4).str[i]
        ref[name] = ref[name].where(ref[name].between(1, 499) & ~flag.isin(["0", "F"]))
    parts = []
    for y in range(2016, 2027):
        path = (
            ROOT
            / "data/mnt/raw/goes"
            / ("goes_2010_2024.parquet" if y < 2025 else "goes_2025.parquet")
            if y < 2026
            else STORE / "goes_2026/goes.parquet"
        )
        frame = pd.read_parquet(
            path,
            columns=list(REQUIRED_GOES_COLUMNS),
            filters=[
                ("timestamp", ">=", pd.Timestamp(f"{y}-01-01", tz="UTC")),
                ("timestamp", "<", pd.Timestamp(f"{y + 1}-01-01", tz="UTC")),
            ],
        )
        if len(frame):
            parts.append(build_daily_goes_features(frame))
    # Historical parquet exports omitted 31 December. Restore these test-time
    # inputs from the original annual NOAA science files, using the Clio reader.
    raw = ROOT / "data/mnt/raw/goes/archive"
    for y in (2024, 2025):
        date = pd.Timestamp(f"{y}-12-31", tz="UTC")
        if any(f.timestamp.dt.floor("D").eq(date).any() for f in parts):
            continue
        records = []
        for sat in (18, 16):
            euv = next(raw.glob(f"sci_euvs-l2-avg1m_g{sat}_y{y}_*.nc"))
            xrs = sorted(raw.glob(f"sci_xrsf-l2-bkd1d_g{sat}_*.nc"))[-1]
            frame = read_euvs_archive(euv, sat, days=pd.DatetimeIndex([date]))
            if not frame.empty:
                records.append(
                    join_archive_background(frame, read_xrs_archive(xrs, sat))
                )
        if records:
            recovered = select_satellite_records(
                pd.concat(records, ignore_index=True), [18, 16]
            )
            parts.append(
                build_daily_goes_features(
                    recovered.assign(goes_euvs_quality_valid=True)
                )
            )
    features = pd.concat(parts, ignore_index=True).set_index("timestamp")
    features.index = features.index.floor("D")
    features = features.sort_index()
    assert features.index.is_unique and ref.index.is_unique
    return ref, features


def make_frame(
    drivers: pd.Series,
    labels: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fitting: bool,
) -> pd.DataFrame:
    series = drivers.asfreq("D")
    x = pd.DataFrame({"latest": series})
    for lag in (1, 2, 7, 27):
        x[f"lag{lag}"] = series.shift(lag)
    for lag in (7, 27):
        x[f"mean{lag}"] = series.rolling(lag).mean()
    x.index += pd.Timedelta(days=2)
    out = []
    for lead in LEADS:
        if not fitting and lead == 120:
            continue
        issues = pd.date_range(start, end, freq="D", inclusive="left")
        valid = issues + pd.Timedelta(hours=lead)
        cols = x.reindex(issues).copy()
        cols["issue_time"] = issues
        cols["valid_time"] = valid
        cols["lead_hours"] = lead
        cols["truth"] = labels.reindex(valid).to_numpy()
        cols["persistence"] = cols.latest
        # Public SET index file follows the target by approximately 45 days.
        cols = cols[(valid + pd.Timedelta(days=46) < end) if fitting else (valid < end)]
        if not fitting and end == STOP:
            cols = cols[cols.valid_time + pd.Timedelta(days=46) < STOP]
        out.append(cols.dropna(subset=["truth", "latest"]))
    return pd.concat(out, ignore_index=True)


def run() -> None:
    ref, features = inputs()
    all_predictions = []
    provenance = []
    start = pd.Timestamp("2011-01-01", tz="UTC")
    for y in (2024, 2025, 2026):
        train_end = pd.Timestamp(f"{y - 1}-01-01", tz="UTC")
        cal_start = pd.Timestamp(f"{y - 1}-10-01", tz="UTC")
        test = pd.Timestamp(f"{y}-01-01", tz="UTC")
        end = min(STOP, pd.Timestamp(f"{y + 1}-01-01", tz="UTC"))
        overlap = features.join(ref[list(INDEX_FEATURE_COLUMNS)], how="inner")
        overlap = overlap.loc[
            (overlap.index >= start)
            & (overlap.index + pd.Timedelta(days=46) < train_end)
        ]
        daily = pd.DataFrame(index=features.index)
        mapping = {}
        for name, cols in INDEX_FEATURE_COLUMNS.items():
            model = _fit_calibration(overlap, name, cols)
            daily[name] = model.predict(features)
            mapping[name] = asdict(model)
        daily.to_parquet(WORK / f"index_inputs_{y}.parquet")
        (WORK / f"goes_mapping_{y}.json").write_text(
            json.dumps(mapping, indent=2) + "\n"
        )
        for name in INDEX_FEATURE_COLUMNS:
            train, selection, cal = [
                make_frame(ref[name], ref[name], a, b, True)
                for a, b in [
                    (start, train_end),
                    (train_end, cal_start),
                    (cal_start, test),
                ]
            ]
            bundle = {
                "models": [],
                "offsets": {},
                "target": name,
                "features": FEATURES,
                "leads": LEADS,
            }
            for alpha in (0.1, 0.5, 0.9):
                model = lgb.LGBMRegressor(
                    objective="quantile",
                    n_estimators=400,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=30,
                    random_state=42,
                    n_jobs=2,
                    verbosity=-1,
                    deterministic=True,
                    force_col_wise=True,
                    alpha=alpha,
                )
                model.fit(
                    train[FEATURES],
                    train.truth,
                    eval_set=[(selection[FEATURES], selection.truth)],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
                bundle["models"].append(model)
            unc = predict(bundle, cal, False)
            for lead in LEADS:
                mask = cal.lead_hours.to_numpy() == lead
                bundle["offsets"][lead] = [
                    float(np.quantile(cal.truth.to_numpy()[mask] - unc[mask, i], a))
                    for i, a in enumerate((0.1, 0.5, 0.9))
                ]
            joblib.dump(bundle, WORK / f"{name}_{y}.joblib")
            pred = make_frame(
                daily[name].where(daily[name] > 0), ref[name], test, end, False
            )
            pred[["q10", "q50", "q90"]] = predict(bundle, pred)
            pred["climate"] = float(train.drop_duplicates("valid_time").truth.median())
            pred["target"] = name
            pred["year"] = y
            all_predictions.append(pred)
            provenance.append(
                dict(
                    year=y,
                    target=name,
                    training=len(train),
                    selection=len(selection),
                    calibration=len(cal),
                    mapper_days=len(
                        overlap.dropna(subset=[name, *INDEX_FEATURE_COLUMNS[name]])
                    ),
                    last_fit_label=train.valid_time.max(),
                    last_selection_label=selection.valid_time.max(),
                    last_calibration_label=cal.valid_time.max(),
                    last_calibration_available=cal.valid_time.max()
                    + pd.Timedelta(days=46),
                    last_test_input_day=pred.issue_time.max() - pd.Timedelta(days=2),
                    last_test_reference=pred.valid_time.max(),
                )
            )
            print(y, name, len(pred), flush=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    assert not predictions.duplicated(
        ["year", "target", "valid_time", "lead_hours"]
    ).any()
    predictions.to_parquet(WORK / "index_predictions.parquet", index=False)
    summarize(predictions).to_csv(
        OUT / "index_scores.csv", index=False, float_format="%.7g"
    )
    pd.DataFrame(provenance).to_csv(OUT / "index_fits.csv", index=False)


if __name__ == "__main__":
    run()
