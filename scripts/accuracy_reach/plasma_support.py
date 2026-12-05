"""Count development examples for regular plasma models on their actual training clocks."""

import json

import joblib
import numpy as np
import pandas as pd

from notebooks.workflows.revalidation import density_recent, temperature

from . import plasma_dlinear
from .plasma import SPEED_RELEASE, speed_calibration
from .plasma_data import (
    HOUR,
    LEADS,
    OUT,
    ROOT,
    STORE,
    jan,
    observations,
    scientific_wind,
)


def count() -> None:
    raw = observations()
    history = temperature.vector_history(raw)
    science = scientific_wind()
    dates = raw.index
    lgb_release = pd.read_csv(
        ROOT / "data/revalidation/frozen/2026-10-12-temperature-v1/training.csv"
    ).set_index(["branch", "lead_hours"])
    dl_release = json.loads(
        (
            ROOT
            / "data/experiments/speed_learning_rates_20261021_v1/lr_0003_selection.json"
        ).read_text()
    )
    release_weights = pd.read_csv(
        ROOT / "data/revalidation/frozen/2026-10-21-speed-release-v3/blend_weights.csv"
    ).set_index("lead_hours")
    rows = []
    for year in (2024, 2025, 2026):
        start, october, finish = (
            jan(year - 1),
            pd.Timestamp(year - 1, 10, 1, tz="UTC"),
            jan(year),
        )
        selection = dict(
            zip(
                density_recent.LEADS,
                density_recent.stage(raw.n, start, october),
                strict=True,
            )
        )
        cal = dict(
            zip(
                density_recent.LEADS,
                density_recent.stage(raw.n, october, finish),
                strict=True,
            )
        )
        for lead in LEADS:
            rows.append(
                dict(
                    year=year,
                    target="n",
                    branch="recent_l1",
                    lead_hours=lead,
                    selection_n=len(selection[lead]),
                    calibration_n=len(cal[lead]),
                )
            )
            end = dates + (lead + 1) * HOUR
            for branch in ["t_history", "tnv_history"]:
                if year == 2026:
                    r = lgb_release.loc[(branch, lead)]
                    tr, sel, ca, it = (
                        int(r.train),
                        int(r.selection),
                        int(r.calibration),
                        int(r.iterations),
                    )
                else:
                    valid = history.t_speed.notna() & raw.t.shift(-lead).notna()
                    if branch == "tnv_history":
                        valid &= history.n_speed.notna() & history.v_speed.notna()
                    daily = valid & ((dates.hour + lead) % 24 == 0)
                    tr = int(
                        (
                            valid
                            & (dates >= jan(2011))
                            & (end <= start)
                            & ((dates.hour + lead) % 6 == 0)
                        ).sum()
                    )
                    sel = int((daily & (dates >= start) & (end <= october)).sum())
                    ca = int((daily & (dates >= october) & (end <= finish)).sum())
                    import lightgbm as lgb

                    it = lgb.Booster(
                        model_file=str(STORE / f"temp_{year}_{lead}_{branch}.txt")
                    ).current_iteration()
                rows.append(
                    dict(
                        year=year,
                        target="t",
                        branch=branch,
                        lead_hours=lead,
                        train_n=tr,
                        selection_n=sel,
                        calibration_n=ca,
                        iterations=it,
                    )
                )
        if year != 2026:
            support = {}
            trained = joblib.load(STORE / f"speed_dlinear_{year}.joblib")
            for first, last in plasma_dlinear.BUCKETS:
                if first > 96:
                    continue
                label = f"{first}-{last}"
                support[label] = dict(epoch=trained["epochs"][label])
                for name, a, b, stride in [
                    ("train_issues", jan(2011), start, 6),
                    ("selection_issues", start, october, 1),
                ]:
                    idx = pd.date_range(a, b - HOUR, freq=f"{stride}h")
                    usable = np.isfinite(plasma_dlinear.histories(raw.v, idx)).all(
                        axis=1
                    )
                    loc = raw.index.get_indexer(idx)[:, None] + np.arange(
                        first, last + 1
                    )
                    target = np.isfinite(raw.v.to_numpy()[loc]) & (
                        loc < raw.index.get_loc(b)
                    )
                    support[label][name] = int((usable & target.any(axis=1)).sum())
        else:
            support = dl_release
        wrapper = joblib.load(SPEED_RELEASE) if year == 2026 else None
        for lead in LEADS:
            bucket = next(
                f"{a}-{b}" for a, b in plasma_dlinear.BUCKETS if a <= lead <= b
            )
            m = support[bucket]
            weight, fb, native = speed_calibration(raw, year, lead, wrapper, science)
            rows.append(
                dict(
                    year=year,
                    target="v",
                    branch="dlinear",
                    lead_hours=lead,
                    train_n=m["train_issues"],
                    selection_n=m["selection_issues"],
                    calibration_n=len(fb),
                    iterations=m["epoch"],
                )
            )
            if year > 2024 and lead < 96:
                if year == 2026:
                    nb = int(release_weights.loc[lead, "fit_pairs"])
                elif lead >= 48:
                    nb = 0
                else:
                    idx = pd.date_range(start, finish - (lead + 1) * HOUR, freq="h")
                    valid = idx + lead * HOUR
                    p = plasma_dlinear.forecast(raw.v, year, idx, lead)
                    direct = science.reindex(valid).to_numpy()
                    nb = int(
                        (
                            np.isfinite(p + direct + raw.v.reindex(valid).to_numpy())
                            & (np.abs(p - direct) > 1e-10)
                        ).sum()
                    )
                rows.append(
                    dict(
                        year=year,
                        target="v",
                        branch="native_blend",
                        lead_hours=lead,
                        weight_fit_n=nb,
                        calibration_n=len(native),
                        native_weight=weight,
                    )
                )
    pd.DataFrame(rows).to_csv(
        OUT / "development_support.csv", index=False, float_format="%.9g"
    )


if __name__ == "__main__":
    count()
