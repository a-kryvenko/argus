"""Replay initial and 15-minute native-L1 updates using the serving forecasters."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from notebooks.workflows.revalidation import cme_l1_hmf_features as features
from notebooks.workflows.revalidation import cme_l1_hmf_model as training
from prophet.services.generation.fast_l1_bt import FEATURES, FastL1BtForecaster
from prophet.services.generation.fast_l1_speed import FastL1SpeedForecaster
from prophet.services.inputs.l1_geomagnetic import STANDALONE_WIND
from .enlil import LEADS, ROOT, STORE
from .geomag_l1_archive import load_streams

OUT = ROOT / "docs/accuracy/reach/fast_l1"
LOCAL = ROOT / "data/experiments/accuracy_reach/fast_l1"
HOUR = pd.Timedelta(hours=1)
MIN = pd.Timedelta(minutes=1)
LATENCY = 15 * MIN


def models(year: int, data: pd.DataFrame) -> tuple[FastL1BtForecaster, list]:
    if year == 2026:
        return FastL1BtForecaster(
            json.loads((ROOT / "configs/models/hmf-fast-l1-v2.json").read_bytes())
        ), []
    split = pd.Timestamp(f"{year - 1}-01-01", tz="UTC")
    end = pd.Timestamp(f"{year - 1}-07-01", tz="UTC")
    rows = training.first_targets(
        data.loc[data.delay_minutes.eq(15) & data.update_minutes.eq(0)]
    )
    rows = rows.loc[rows.features_ready]
    audit = []

    def fit(target, kind, cols):
        good = rows.loc[rows[target].notna()]
        train = good.loc[good.valid_time.add(HOUR).le(split)]
        cal = good.loc[good.issue_time.ge(split) & good.valid_time.add(HOUR).le(end)]
        audit.append(
            dict(
                year=year,
                target=target,
                fit=len(train),
                calibration=len(cal),
                fit_last_end=train.valid_time.max() + HOUR,
                cal_last_end=cal.valid_time.max() + HOUR,
            )
        )
        return training.fitted(kind, cols, train, cal, target)

    bundle = fit("bt", "tree", list(FEATURES))
    bundle["model_sha256"] = hashlib.sha256(bundle["model_text"].encode()).hexdigest()
    bundle["southward"] = fit("bs", "linear", ["x_bs_mean_5m", "x_lead_hours"])
    return FastL1BtForecaster(bundle), audit


def replay() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    archived = features.OUTPUT / "features.parquet"
    manifest = json.loads((features.OUTPUT / "features_manifest.json").read_bytes())
    if (
        hashlib.sha256(archived.read_bytes()).hexdigest()
        != manifest["output_sha256"][archived.name]
    ):
        raise ValueError("Fast HMF feature digest mismatch")
    ready = pd.read_parquet(archived)
    speed = FastL1SpeedForecaster(
        json.loads((ROOT / "configs/models/speed-fast-l1-v1.json").read_bytes())
    )
    forecasts, audits = [], []
    for year in (2024, 2025, 2026):
        hmf, audit = models(year, ready)
        audits.extend(audit)
        if year == 2026:
            streams, triggers, start, end, _ = load_streams()
        else:
            streams, triggers, start, end, _ = features.read_sources(
                features.ARCHIVE, year
            )
        wind = pd.concat(
            [streams["mag"][["bt", "bz"]], streams["plasma"][["v", "n"]]], axis=1
        ).sort_index()
        wind = wind.rename(
            columns={key: field for key, (field, _) in STANDALONE_WIND.items()}
        )
        wind["received_at"] = wind.index + MIN + LATENCY
        wind["plasma_received_at"] = wind.received_at
        # The quality-filtered native archive exposes the operational active stream.
        wind["spacecraft"] = wind["plasma_speed_spacecraft"] = "active"
        truth = pd.concat(
            [streams["mag"][["bt", "bs"]], streams["plasma"][["v"]]], axis=1
        ).sort_index()
        hour = truth.resample("h")
        truth = hour.mean().where(hour.count().ge(45))
        for trigger in triggers.itertuples():
            first = trigger.trigger_time + MIN + LATENCY
            if trigger.trigger_time not in wind.index:
                continue
            for stage in (0, 15):
                cutoff = trigger.trigger_time + stage * MIN
                issue = first + stage * MIN
                window = wind.loc[trigger.trigger_time - 59 * MIN : cutoff]
                for forecaster, fields in [
                    (speed, {"v_point": ("v", 0)}),
                    (
                        hmf,
                        {
                            f"p_{name}_ge_{threshold}": (name, threshold)
                            for name in ("bt", "bs")
                            for threshold in (5, 10, 15)
                        },
                    ),
                ]:
                    pred = forecaster.forecast_frame(
                        window, trigger=trigger, issue_time=issue, cutoff=cutoff
                    )
                    if pred is None:
                        continue
                    pred = pred.loc[
                        pred.valid_time.add(HOUR).le(end) & pred.valid_time.ge(start)
                    ]
                    for col, (name, threshold) in fields.items():
                        truth_column = truth[name].reindex(pred.valid_time)
                        forecasts.append(
                            pd.DataFrame(
                                dict(
                                    year=year,
                                    target=name,
                                    threshold=threshold,
                                    trigger=trigger.trigger_time,
                                    issue=issue,
                                    stage=stage,
                                    valid_time=pred.valid_time.to_numpy(),
                                    argus=pred[col].to_numpy(),
                                    truth=truth_column.to_numpy(),
                                )
                            )
                        )
    data = pd.concat(forecasts, ignore_index=True)
    data["hours_to_start"] = (data.valid_time - data.issue) / HOUR
    if (data.hours_to_start < 0).any() or (data.issue <= data.trigger).any():
        raise ValueError("Invalid native L1 issuance time")
    data.to_parquet(LOCAL / "forecasts.parquet", index=False)
    pd.DataFrame(audits).to_csv(OUT / "fits.csv", index=False)


def wind_errors() -> pd.DataFrame:
    data = pd.read_parquet(LOCAL / "forecasts.parquet")
    all_runs = pd.read_parquet(STORE / "runs_hourly.parquet")
    # Searches by public release time alone would wrongly prefer a later republication of an older run.
    targets = data[["issue", "valid_time"]].drop_duplicates()
    eligible = targets.merge(all_runs, on="valid_time")
    eligible = (
        eligible[eligible.ready_at <= eligible.issue]
        .sort_values(["created_at", "run"])
        .drop_duplicates(["issue", "valid_time"], keep="last")
    )
    data = data.merge(
        eligible[["issue", "valid_time", "v", "bt"]],
        on=["issue", "valid_time"],
        how="left",
        validate="many_to_one",
    )
    data = data.dropna(subset=["argus", "truth"]).copy()
    vals = np.where(data.target.eq("v"), data.v, data.bt)
    data["obs"] = np.where(
        data.threshold.eq(0), data.truth, data.truth.ge(data.threshold).astype(float)
    )
    data["noaa"] = np.where(
        data.target.eq("bs") | ~np.isfinite(vals),
        np.nan,
        np.where(data.threshold.eq(0), vals, (vals >= data.threshold).astype(float)),
    )
    numeric = data.threshold.eq(0)
    for system in ["argus", "noaa"]:
        err = data[system] - data.obs
        data[system + "_error"] = np.where(numeric, err.abs(), err**2)
    return data


def score() -> None:
    data = wind_errors()
    result = []
    for key, g in data.groupby(["year", "target", "threshold", "stage"]):
        # Latest eligible trigger per physical target within each issuance stage and reporting window.
        windows = [("native", g)] + [
            (f"exact_{lead}h", g[g.hours_to_start.eq(lead)]) for lead in LEADS
        ]
        for label, subset in windows:
            unique = subset.sort_values(["issue", "trigger"]).drop_duplicates(
                "valid_time", keep="last"
            )
            pairs = unique.dropna(subset=["noaa"])
            ci = [np.nan, np.nan]
            if len(pairs) > 1:
                delta = (
                    (pairs.argus_error - pairs.noaa_error)
                    .groupby(pairs.valid_time.dt.strftime("%G-%V"))
                    .agg(["sum", "size"])
                    .to_numpy()
                )
                if len(delta) >= 6:
                    draw = np.random.default_rng(20261205).integers(
                        len(delta), size=(2000, len(delta))
                    )
                    ci = np.quantile(
                        delta[draw, 0].sum(axis=1) / delta[draw, 1].sum(axis=1),
                        [0.025, 0.975],
                    )
            result.append(
                dict(
                    zip(["year", "target", "threshold", "stage"], key),
                    horizon=label,
                    n=len(unique),
                    events=unique.obs.sum() if key[2] else None,
                    first_valid=unique.valid_time.min(),
                    last_valid=unique.valid_time.max(),
                    argus=unique.argus_error.mean(),
                    pairs=len(pairs),
                    argus_paired=pairs.argus_error.mean(),
                    noaa=pairs.noaa_error.mean(),
                    delta=(pairs.argus_error - pairs.noaa_error).mean(),
                    ci95_low=ci[0],
                    ci95_high=ci[1],
                )
            )
    pd.DataFrame(result).to_csv(OUT / "scores.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["replay", "score"])
    {"replay": replay, "score": score}[parser.parse_args().stage]()
