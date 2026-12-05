"""Train fixed daily F10.7 candidates and replay observed Penticton issue vintages."""

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge


SOURCE_URL = "https://celestrak.org/SpaceData/SW-All.csv"
TRAIN_BEGIN = pd.Timestamp("2011-01-01")
SELECTION_BEGIN = pd.Timestamp("2025-01-01")
CALIBRATION_BEGIN = pd.Timestamp("2025-10-01")
TEST_BEGIN = pd.Timestamp("2026-01-01")
LOW, HIGH = 40.0, 500.0
FEATURE_SETS = (
    ("trend",),
    ("trend3",),
    ("week",),
    ("rotation",),
    ("trend", "week"),
    ("trend", "rotation"),
    ("week", "rotation"),
    ("trend", "week", "rotation"),
    ("trend", "week", "rotation", "level"),
    ("trend", "trend3", "week", "rotation"),
)


def read_history(path):
    rows = pd.read_csv(
        path, usecols=["DATE", "F10.7_OBS", "F10.7_DATA_TYPE"], parse_dates=["DATE"]
    )
    observed = (
        rows.loc[
            rows["F10.7_DATA_TYPE"].eq("OBS")
            & rows.DATE.ge(TRAIN_BEGIN)
            & rows.DATE.lt(TEST_BEGIN)
        ]
        .set_index("DATE")["F10.7_OBS"]
        .asfreq("D")
    )
    return observed.where(observed.between(LOW, HIGH))


def development_frame(series, lag):
    return pd.DataFrame(
        {
            "latest": series,
            "target": series.shift(-lag),
            "target_day": series.index + pd.Timedelta(days=lag),
            "trend": series.diff().clip(-35, 35),
            "trend3": (series - series.shift(3)).clip(-40, 40),
            "week": (series.shift().rolling(7).mean() - series).clip(-40, 40),
            "rotation": (series.shift(27 - lag) - series.shift(27)).clip(-40, 40),
            "level": (series - 120).clip(-100, 150),
        }
    ).dropna(subset=["latest", "target"])


def point(frame, intercept, weights):
    ready = frame[list(weights)].notna().all(axis=1)
    correction = np.full(len(frame), intercept, dtype=float)
    for term, beta in weights.items():
        correction += beta * frame[term].to_numpy()
    return (
        frame.latest
        + pd.Series(correction.clip(-40, 40), index=frame.index).where(ready, 0)
    ).clip(LOW, HIGH)


def offsets(errors):
    lower, upper = np.quantile(errors, [0.1, 0.9])
    return [float(min(0, lower)), float(max(0, upper))]


def fit(series):
    parameters, selection = {}, []
    for lag in range(1, 9):
        rows = development_frame(series, lag)
        train = rows.loc[rows.target_day.lt(SELECTION_BEGIN)]
        select = rows.loc[
            (rows.index >= SELECTION_BEGIN) & rows.target_day.lt(CALIBRATION_BEGIN)
        ]
        calibrate = rows.loc[
            (rows.index >= CALIBRATION_BEGIN) & rows.target_day.lt(TEST_BEGIN)
        ]
        persistence_mae = (select.target - select.latest).abs().mean()
        candidates = [(persistence_mae, "persistence", 0.0, {})]
        for terms in FEATURE_SETS:
            complete = train.dropna(subset=list(terms))
            feature_values = complete[list(terms)].to_numpy() / 20
            increments = (complete.target - complete.latest).to_numpy()
            for model in (HuberRegressor(alpha=15, max_iter=500), Ridge(alpha=30)):
                model.fit(feature_values, increments)
                intercept = float(model.intercept_)
                weights = dict(zip(terms, map(float, model.coef_ / 20)))
                mean_abs_error = (
                    (select.target - point(select, intercept, weights)).abs().mean()
                )
                candidates.append(
                    (mean_abs_error, type(model).__name__, intercept, weights)
                )
        best_mae = min(item[0] for item in candidates)
        mae, method, intercept, weights = min(
            (item for item in candidates if item[0] <= best_mae + 0.10),
            key=lambda item: (len(item[3]), item[0]),
        )
        ready = calibrate[list(weights)].notna().all(axis=1)
        errors = calibrate.loc[ready, "target"] - point(
            calibrate.loc[ready], intercept, weights
        )
        parameters[str(lag)] = {
            "intercept": intercept,
            "weights": weights,
            "residual_offsets": offsets(errors),
            "persistence_offsets": offsets(calibrate.target - calibrate.latest),
        }
        selection.append(
            {
                "lag": lag,
                "method": method,
                "features": ",".join(weights),
                "fit_rows": len(train.dropna(subset=list(weights))),
                "selection_rows": len(select),
                "calibration_rows": int(ready.sum()),
                "selection_mae": mae,
                "best_selection_mae": best_mae,
                "persistence_mae": persistence_mae,
            }
        )
    return parameters, pd.DataFrame(selection)
