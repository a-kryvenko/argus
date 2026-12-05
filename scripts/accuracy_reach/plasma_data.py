"""Common time axis and raw data for the plasma REACH folds."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/experiments/accuracy_reach_v1/plasma"
OUT = ROOT / "docs/accuracy/reach/plasma"
LEADS = (1, 3, 6, 12, 24, 48, 72, 96)
HOUR = pd.Timedelta(hours=1)
AS_OF = pd.Timestamp("2026-12-05", tz="UTC")
PROSWIN = (
    ROOT / "data/experiments/proswin_check_v1/downloads/predictions_on_new_data.zip"
)
EXTENDED = ROOT / "data/mnt/accuracy_reach/plasma/omni2_2026.dat.gz"
RAW = ROOT / "data/clean/omni_hourly"
FILL = {"v": 9999.0, "n": 999.9, "t": 9999999.0}


def jan(year: int) -> pd.Timestamp:
    return pd.Timestamp(year, 1, 1, tz="UTC")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observations() -> pd.DataFrame:
    historical = pd.concat(
        [
            pd.read_parquet(RAW / f"omni_{year}.parquet", columns=["issue_time", *FILL])
            for year in range(2010, 2026)
        ]
    ).set_index("issue_time")
    tail = pd.read_csv(EXTENDED, sep=r"\s+", header=None, usecols=[0, 1, 2, 22, 23, 24])
    index = pd.to_datetime(
        tail[0].astype(str) + tail[1].astype(str).str.zfill(3), format="%Y%j", utc=True
    ) + pd.to_timedelta(tail[2], unit="h")
    tail = tail.set_axis(index).rename(columns={22: "t", 23: "n", 24: "v"})[list(FILL)]
    data = pd.concat([historical, tail]).sort_index().asfreq("h").astype(float)
    if not data.index.is_unique:
        raise ValueError("Duplicate hourly observations")
    data = data.loc[data.index + HOUR <= AS_OF]
    for name, sentinel in FILL.items():
        data[name] = data[name].where(data[name].ge(0) & data[name].lt(sentinel))
    return data


def scientific_wind() -> pd.Series:
    records = pd.read_csv(PROSWIN, usecols=["date", "fold_1_predicted_mean"])
    result = records.set_index(
        pd.to_datetime(records.date, utc=True)
    ).fold_1_predicted_mean
    if not result.index.is_unique:
        raise ValueError("Duplicate valid slots")
    return result.sort_index()


def target_frame(truth: pd.Series, year: int, lead: int) -> pd.DataFrame:
    end = min(jan(year + 1), AS_OF)
    issue = pd.date_range(jan(year), end - (lead + 1) * HOUR, freq="h")
    target = issue + lead * HOUR
    return pd.DataFrame(
        {
            "issue_time": issue,
            "valid_time": target,
            "lead_hours": lead,
            "truth": truth.reindex(target).to_numpy(),
            "persistence": truth.shift(1).ffill(limit=2).reindex(issue).to_numpy(),
        }
    )


def interval(delta: pd.Series, groups: pd.Series) -> tuple[float, float, int]:
    stats = (
        pd.DataFrame({"delta": delta, "block": groups})
        .groupby("block")
        .delta.agg(["sum", "size"])
    )
    if len(stats) < 6:
        return np.nan, np.nan, len(stats)
    sums, counts = stats["sum"].to_numpy(), stats["size"].to_numpy()
    idx = np.random.default_rng(42).integers(len(stats), size=(4000, len(stats)))
    low, high = np.quantile(
        sums[idx].sum(axis=1) / counts[idx].sum(axis=1), [0.025, 0.975]
    )
    return float(low), float(high), len(stats)
