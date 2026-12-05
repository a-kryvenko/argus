"""Score density, temperature and wind threshold forecasts at every hourly lead."""

import joblib
import numpy as np
import pandas as pd

from .enlil_curve import enlil_by_lead
from .plasma import (
    SPEED_RELEASE,
    THRESHOLDS,
    archived_wind,
    density,
    speed_point,
    temp,
)
from .plasma_cme import publications
from .plasma_curve import HOURLY_LEADS, wind_forecast_matrices
from .plasma_data import LEADS, OUT, observations, scientific_wind

KEYS = ["target", "year", "lead_hours"]
METRICS = ["argus_n", "argus", "paired_n", "argus_paired", "noaa_paired"]


def losses(
    target: str, year: int, lead: int, own: np.ndarray, reference: np.ndarray
) -> dict:
    own_valid = np.isfinite(own)
    paired = own_valid & np.isfinite(reference)
    return dict(
        target=target,
        year=year,
        lead_hours=lead,
        argus_n=own_valid.sum(),
        argus=own[own_valid].mean(),
        paired_n=paired.sum(),
        argus_paired=own[paired].mean(),
        noaa_paired=reference[paired].mean(),
    )


def forecast_errors(
    target: str, year: int, frame: pd.DataFrame, noaa: pd.DataFrame
) -> list[dict]:
    keys = ["issue_time", "valid_time", "lead_hours"]
    matched = frame[keys + ["truth", "q50"]].merge(
        noaa[keys + [target]], on=keys, how="left", validate="one_to_one"
    )
    return [
        losses(
            target,
            year,
            int(h),
            (g.q50 - g.truth).abs().to_numpy(),
            (g[target] - g.truth).abs().to_numpy(),
        )
        for h, g in matched.groupby("lead_hours")
    ]


def speed_scores(
    year: int,
    raw: pd.DataFrame,
    records: list,
    native: pd.DataFrame,
    noaa: pd.DataFrame,
) -> list[dict]:
    issues, _, increments = wind_forecast_matrices(year, raw, records, native)
    science = scientific_wind()
    release = joblib.load(SPEED_RELEASE) if year == 2026 else None
    forecasts = native.reset_index()
    rows = []
    for h, runs in noaa.groupby("lead_hours"):
        h = int(h)
        data, fallback, blended = speed_point(raw, year, h, forecasts, release, science)
        idx = issues.get_indexer(data.issue_time)
        if (idx < 0).any():
            raise ValueError(f"Unknown issue for {year}, +{h} h")
        baseline = data.q50.to_numpy()
        point = baseline + increments[idx, h - 1]
        forecast = runs.set_index("valid_time").v.reindex(data.valid_time).to_numpy()
        truth = data.truth.to_numpy()
        rows.append(
            losses(
                "v_base", year, h, np.abs(baseline - truth), np.abs(forecast - truth)
            )
        )
        use_native = data["mode"].ne("fallback").to_numpy()
        for k in THRESHOLDS:
            prob = np.full(len(data), np.nan)
            for active, samples in [(~use_native, fallback), (use_native, blended)]:
                finite = active & np.isfinite(point)
                if finite.any():
                    prob[finite] = 1 - np.searchsorted(
                        samples, k - point[finite], side="left"
                    ) / len(samples)
            event = np.where(np.isfinite(truth), truth >= k, np.nan)
            noaa_event = np.where(np.isfinite(forecast), forecast >= k, np.nan)
            rows.append(
                losses(f"v{k}", year, h, (prob - event) ** 2, (noaa_event - event) ** 2)
            )
    return rows


def check_anchors(result: pd.DataFrame) -> None:
    own = pd.read_csv(OUT / "scores.csv").replace({"target": {"v": "v_base"}})
    peers = (
        pd.read_csv(OUT / "paired.csv")
        .query("regime == 'all'")
        .replace({"target": {"v": "v_base"}})
    )
    numeric = own[KEYS + ["n", "mae"]].merge(
        peers[KEYS + ["n", "argus_mae", "noaa_mae"]], on=KEYS, validate="one_to_one"
    )
    references = [
        numeric.rename(
            columns=dict(
                n_x="argus_n",
                mae="argus",
                n_y="paired_n",
                argus_mae="argus_paired",
                noaa_mae="noaa_paired",
            )
        )
    ]
    own = pd.read_csv(OUT / "cme_scores.csv").query("regime == 'all'")
    peers = pd.read_csv(OUT / "cme_paired.csv").query("regime == 'all'")
    for k in THRESHOLDS:
        a = own[["year", "lead_hours", "n", f"brier_{k}"]].rename(
            columns={"n": "argus_n", f"brier_{k}": "argus"}
        )
        b = peers[["year", "lead_hours", "n", f"brier_{k}", f"ref_brier_{k}"]].rename(
            columns={
                "n": "paired_n",
                f"brier_{k}": "argus_paired",
                f"ref_brier_{k}": "noaa_paired",
            }
        )
        references.append(
            a.merge(b, on=["year", "lead_hours"], validate="one_to_one").assign(
                target=f"v{k}"
            )
        )
    expected = pd.concat(references).set_index(KEYS).sort_index()
    anchors = result[result.lead_hours.isin(LEADS)].set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(anchors.index, expected.index)
    np.testing.assert_array_equal(
        anchors[["argus_n", "paired_n"]], expected[["argus_n", "paired_n"]]
    )
    for column in ("argus", "argus_paired", "noaa_paired"):
        np.testing.assert_allclose(
            anchors[column], expected[column], rtol=1e-8, atol=1e-6
        )


def run() -> None:
    raw = observations()
    native = (
        archived_wind()
        .drop_duplicates("valid_time", keep="first")
        .set_index("valid_time")
    )
    records, _ = publications()
    rows = []
    for year in (2024, 2025, 2026):
        noaa = enlil_by_lead(year, ("v", "n", "t"))
        n = density(raw, year, HOURLY_LEADS, load_fit=True)
        rows.extend(forecast_errors("n", year, n, noaa))
        del n
        t = temp(raw, year, HOURLY_LEADS, save_heads=False)
        rows.extend(forecast_errors("t", year, t, noaa))
        del t
        rows.extend(speed_scores(year, raw, records, native, noaa))
        print(f"Finished plasma curves for {year}", flush=True)
    scores = pd.DataFrame(rows, columns=KEYS + METRICS).sort_values(KEYS)
    if (
        len(scores) != 6 * 3 * 96
        or scores.duplicated(KEYS).any()
        or not np.isfinite(scores[METRICS]).all(axis=None)
    ):
        raise ValueError("Incomplete hourly plasma curves")
    check_anchors(scores)
    scores.to_csv(OUT / "other_hourly_curves.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    run()
