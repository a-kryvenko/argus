"""Verify the public CME-corrected wind forecast at every hourly lead."""

import joblib
import numpy as np
import pandas as pd

from .enlil_curve import wind_speed_by_lead
from .plasma import archived_wind
from .plasma_cme import RELEASE, event_correction, full_background, publications
from .plasma_data import AS_OF, HOUR, OUT, STORE, jan, observations

HOURLY_LEADS = tuple(range(1, 97))


def wind_forecast_matrices(
    year: int, raw: pd.DataFrame, records: list, native: pd.DataFrame
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Return issue times, background speeds and CME increments at leads 1–96."""
    start = jan(year)
    stop = min(jan(year + 1), AS_OF)
    issues = pd.date_range(start, stop - 2 * HOUR, freq="h")
    background = full_background(year, raw, issues, native)
    model_path = RELEASE if year == 2026 else STORE / f"cme_peak_{year}.joblib"
    increments, _, _, _ = event_correction(
        year,
        raw,
        records,
        native,
        joblib.load(model_path),
        issues,
        background,
        HOURLY_LEADS,
    )
    return issues, background, increments


def paired_wind_scores(
    year: int, raw: pd.DataFrame, records: list, native: pd.DataFrame
) -> pd.DataFrame:
    start = jan(year)
    stop = min(jan(year + 1), AS_OF)
    issues, background, increments = wind_forecast_matrices(year, raw, records, native)
    noaa = wind_speed_by_lead(year)
    pairs = noaa.loc[
        noaa.issue_time.ge(start) & (noaa.valid_time + HOUR).le(stop)
    ].copy()
    row = issues.get_indexer(pairs.issue_time)
    if (row < 0).any():
        raise ValueError(f"Unmatched issue time in {year}")
    column = pairs.lead_hours.to_numpy() - 1
    pairs["argus"] = background[row, column] + increments[row, column]
    pairs["truth"] = raw.v.reindex(pairs.valid_time).to_numpy()
    pairs = pairs.dropna(subset=["argus", "v", "truth"])
    pairs["argus_error"] = (pairs.argus - pairs.truth).abs()
    pairs["noaa_error"] = (pairs.v - pairs.truth).abs()
    scores = pairs.groupby("lead_hours").agg(
        paired_n=("truth", "size"),
        argus_paired=("argus_error", "mean"),
        noaa_paired=("noaa_error", "mean"),
    )
    if tuple(scores.index) != HOURLY_LEADS:
        raise ValueError(f"Missing exact verification lead in {year}")
    scores.insert(0, "year", year)
    return scores.reset_index()


def run() -> None:
    raw = observations()
    records, _ = publications()
    native = (
        archived_wind()
        .drop_duplicates("valid_time", keep="first")
        .set_index("valid_time")
    )
    scores = pd.concat(
        [paired_wind_scores(year, raw, records, native) for year in (2024, 2025, 2026)],
        ignore_index=True,
    )
    reference = pd.read_csv(OUT / "cme_paired.csv").query("regime == 'all'")
    check = reference.merge(
        scores, on=["year", "lead_hours"], how="left", validate="one_to_one"
    )
    np.testing.assert_array_equal(check.paired_n, check.n)
    np.testing.assert_allclose(check.argus_paired, check.mae, rtol=0, atol=1e-5)
    np.testing.assert_allclose(check.noaa_paired, check.noaa_mae, rtol=0, atol=1e-7)
    columns = ["year", "lead_hours", "paired_n", "argus_paired", "noaa_paired"]
    scores.to_csv(
        OUT / "speed_curve.csv", columns=columns, index=False, float_format="%.9g"
    )


if __name__ == "__main__":
    run()
