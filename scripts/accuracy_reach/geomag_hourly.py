"""Use the released Dst and IMF training recipes, split by bucket to bound RAM."""

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from clio.providers.omni import parse_annual
from forecast_core.data_pipelines.observations import build_features
from forecast_core.inference.imf.features import build_imf_features
from sklearn.linear_model import LogisticRegression

from notebooks.lib.artifacts.integrity import digest
from notebooks.workflows.revalidation import imf, tabular

from .geomag_ordinal import LEADS, ROOT, STORE, bounds

OMNI_LATE = ROOT / "data/mnt/accuracy_reach/geomag/omni2_2026.dat"
QUANTILES = (0.1, 0.5, 0.9)


def test_archive(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw, prior, _ = tabular.source_frame(year if year < 2026 else 2025)
    if year < 2026:
        return raw, prior
    extra = parse_annual(OMNI_LATE.read_text(), year).set_index("timestamp")
    raw = (
        pd.concat([raw.loc[raw.index.year < year], extra.reindex(columns=raw.columns)])
        .sort_index()
        .asfreq("h")
    )
    prior = raw.shift(1)
    for col, hours in [("kp", 3), ("ap", 3), ("f10_7", 24)]:
        val = raw[col].resample(f"{hours}h").first()
        val.index += pd.Timedelta(hours=hours)
        prior[col] = val.reindex(
            raw.index, method="ffill", tolerance=pd.Timedelta(hours=hours)
        )
    return raw, build_features(prior).replace([np.inf, -np.inf], np.nan)


def frame(
    raw: pd.Series,
    features: pd.DataFrame,
    columns: list[str],
    year: int,
    role: str,
    leads: list[int],
    target: str,
) -> pd.DataFrame:
    start, end = bounds(year, role)
    targets = pd.date_range(
        start, end, inclusive="left", freq="6h" if role == "train" else "h"
    )
    prior = features[target]
    if target in ("bt", "bs") and role == "test":
        metrics = ("bx", "by", "bz", "v", "n", "t")
        available = (
            features[[f"{name}_observed" for name in metrics]]
            .rolling(168, min_periods=1)
            .sum()
            .gt(0)
            .all(axis=1)
        )
    else:
        available = prior.notna()
    pieces = []
    for h in leads:
        issue = targets - pd.Timedelta(hours=h)
        value = raw.reindex(targets).to_numpy()
        persistence = prior.reindex(issue).to_numpy()
        keep = (
            (issue >= start)
            & np.isfinite(value)
            & available.reindex(issue, fill_value=False).to_numpy()
        )
        valid, issue = targets[keep], issue[keep]
        f = features.reindex(issue)[
            [name for name in columns if name != "lead_hours"]
        ].astype("float32")
        f["lead_hours"] = np.float32(h)
        f["truth"] = value[keep]
        f["valid_time"] = valid
        f["issue_time"] = issue
        f["persistence"] = persistence[keep]
        pieces.append(f)
    return pd.concat(pieces, ignore_index=True)


def fit_bucket(
    target: str,
    a: pd.DataFrame,
    b: pd.DataFrame,
    c: pd.DataFrame,
    columns: list[str],
    parent: dict,
) -> dict:
    if target == "dst":
        params = next(iter(parent["models"].values())).get_params()
        params.update(
            device="cpu",
            n_jobs=2,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            random_state=42,
        )
        models = []
        for alpha in QUANTILES:
            m = lgb.LGBMRegressor(**{**params, "alpha": alpha})
            m.fit(
                a[columns],
                a.truth,
                eval_set=[(b[columns], b.truth)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            models.append(m)
        raw_q = np.sort(
            np.column_stack([m.predict(c[columns]) for m in models]), axis=1
        )
        offsets = {
            int(h): [
                float(np.quantile(c.truth.to_numpy()[ids] - raw_q[ids, j], alpha))
                for j, alpha in enumerate(QUANTILES)
            ]
            for h, ids in c.groupby("lead_hours").indices.items()
        }
        return {"models": models, "offsets": offsets}
    heads = []
    for threshold in imf.THRESHOLDS:
        y = a.truth.ge(threshold)
        yc = c.truth.ge(threshold)
        if y.nunique() == 1:
            m = float(y.iloc[0])
        else:
            m = lgb.LGBMClassifier(**{**imf.PARAMS, "n_jobs": 2})
            m.fit(
                a[columns],
                y,
                eval_set=[(b[columns], b.truth.ge(threshold))],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
        p = np.clip(imf.probability(m, c[columns]), 1e-6, 1 - 1e-6)
        mapping = (
            float(yc.mean())
            if yc.nunique() == 1
            else LogisticRegression(random_state=42, max_iter=1000).fit(
                np.log(p / (1 - p)).reshape(-1, 1), yc
            )
        )
        heads.append((m, mapping))
    return {"models": heads}


def forecast(target: str, year: int, leads: tuple[int, ...]) -> pd.DataFrame:
    raw, prior = test_archive(year)
    if target == "dst":
        path = ROOT / "data/models/argus-dst-revalidated-2026-v1.joblib"
        production = joblib.load(path)
        parent = joblib.load(ROOT / "data/models/argus-dst-q-v2.joblib")
        columns = parent["feature_columns"]
        buckets = tabular.bucket_specs(parent)
    else:
        path = ROOT / f"data/models/argus-{target}-revalidated-2026-v2.joblib"
        production = joblib.load(path)
        parent = {}
        prior, labels = build_imf_features(raw)
        raw[target] = labels[f"target_{target}"]
        columns = production["columns"]
        buckets = sorted({(h["lo"], h["hi"]) for h in production["models"]})
    release = (
        "2026-10-15-ap-dst-release-v1"
        if target == "dst"
        else "2026-10-15-imf-release-v1"
    )
    approved = json.loads(
        (ROOT / "data/revalidation/frozen" / release / "status.json").read_text()
    )["models"][target]
    if digest(path) != approved["sha256"]:
        raise ValueError(f"Unverified release {path}")
    if year < 2026:
        # Limit the development frames physically as well as filtering every issue and label by split.
        stop, _ = bounds(year, "test")
        dev_raw = raw.loc[raw.index < stop, target]
        dev_features = prior.loc[prior.index < stop]
    outputs = []
    for lo, hi in buckets:
        wanted = [h for h in leads if lo <= h <= hi]
        if not wanted:
            continue
        lead_list = list(range(lo, hi + 1))
        if year < 2026:
            checkpoint = STORE / f"{target}_fit_{year}_{lo}_{hi}.joblib"
            if not checkpoint.is_file():
                a, b, c = [
                    frame(dev_raw, dev_features, columns, year, r, lead_list, target)
                    for r in ("train", "selection", "calibration")
                ]
                print("fit", target, year, lo, hi, len(a), flush=True)
                weights = fit_bucket(target, a, b, c, columns, parent)
                weights["fit_ranges"] = {
                    r: [
                        str(x.issue_time.min()),
                        str(x.valid_time.max() + pd.Timedelta(hours=1)),
                    ]
                    for r, x in zip(
                        ("train", "selection", "calibration"), (a, b, c), strict=True
                    )
                }
                del a, b, c
                joblib.dump(weights, checkpoint, compress=3)
            else:
                weights = joblib.load(checkpoint)
            for role, (first, last) in weights["fit_ranges"].items():
                start, stop = bounds(year, role)
                if not start <= pd.Timestamp(first) <= pd.Timestamp(last) <= stop:
                    raise ValueError(f"Checkpoint crosses {role} boundary")
        f = frame(raw[target], prior, columns, year, "test", wanted, target)
        result = f[
            ["issue_time", "valid_time", "lead_hours", "truth", "persistence"]
        ].copy()
        if target == "dst":
            if year == 2026:
                q = tabular.predictions(dict(**production, features=columns), f)
            else:
                q = np.sort(
                    np.column_stack([m.predict(f[columns]) for m in weights["models"]]),
                    axis=1,
                )
                q = np.sort(
                    q + np.stack([weights["offsets"][int(h)] for h in f.lead_hours]),
                    axis=1,
                )
            result[["q10", "q50", "q90"]] = q
        else:
            if year == 2026:
                probabilities = imf.predict(production, f)
            else:
                predicted = []
                for fitted, mapping in weights["models"]:
                    p = np.clip(imf.probability(fitted, f[columns]), 1e-6, 1 - 1e-6)
                    predicted.append(
                        imf.probability(mapping, np.log(p / (1 - p)).reshape(-1, 1))
                    )
                probabilities = np.minimum.accumulate(
                    np.column_stack(predicted), axis=1
                )
            result[["p5", "p10", "p15"]] = probabilities
        result["lead_hours"] = result.lead_hours.astype(int)
        outputs.append(result)
    return pd.concat(outputs, ignore_index=True)


def run(target: str, year: int) -> None:
    merged = forecast(target, year, LEADS)
    merged.to_parquet(STORE / f"{target}_{year}.parquet", index=False)
    print(target, year, merged.groupby("lead_hours").size().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["bt", "bs", "dst"])
    parser.add_argument("years", type=int, nargs="+")
    args = parser.parse_args()
    for test_year in args.years:
        run(args.target, test_year)
