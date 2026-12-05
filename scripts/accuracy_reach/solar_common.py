"""Shared output and score definitions for daily solar and orbit-conditioned density."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
STORE = ROOT / "data/mnt/accuracy_reach/solar"
WORK = ROOT / "data/experiments/accuracy_reach_solar"
OUT = ROOT / "docs/accuracy/reach/solar"
HOURS = (1, 3, 6, 12, 24, 48, 72, 96)
STOP = pd.Timestamp("2026-12-05", tz="UTC")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def paired_interval(days: pd.Series, delta: pd.Series) -> tuple[float, float]:
    if len(days) == 0:
        return np.nan, np.nan
    start = pd.Timestamp(f"{days.iloc[0].year}-01-01", tz="UTC")
    blocks = (days.dt.floor("D") - start).dt.days // 7
    table = delta.groupby(blocks).agg(["sum", "size"])
    if len(table) < 6:
        return np.nan, np.nan
    draw = np.random.default_rng(42).integers(len(table), size=(2000, len(table)))
    mean = table["sum"].to_numpy()[draw].sum(axis=1) / table["size"].to_numpy()[
        draw
    ].sum(axis=1)
    return tuple(np.quantile(mean, [0.025, 0.975]))


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (target, year, lead), group in frame.groupby(["target", "year", "lead_hours"]):
        err = group.q50 - group.truth
        persistence_error = (group.persistence - group.truth).abs()
        pers = persistence_error.mean()
        delta = err.abs() - persistence_error
        low, high = paired_interval(group.valid_time, delta)
        climate = (group.climate - group.truth).abs().mean()
        pinball = [
            np.maximum(
                a * (group.truth - group[col]), (a - 1) * (group.truth - group[col])
            ).mean()
            for a, col in zip([0.1, 0.5, 0.9], ["q10", "q50", "q90"])
        ]
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = min(pd.Timestamp(f"{year + 1}-01-01", tz="UTC"), STOP)
        days = pd.date_range(start, end, freq="D", inclusive="left")
        expected = int((days - pd.Timedelta(hours=lead) >= start).sum())
        interval = (
            group.q90
            - group.q10
            + 10 * (group.q10 - group.truth).clip(lower=0)
            + 10 * (group.truth - group.q90).clip(lower=0)
        )
        rows.append(
            dict(
                target=target,
                year=year,
                lead_hours=lead,
                n=len(group),
                first_valid=group.valid_time.min(),
                last_valid=group.valid_time.max(),
                mae=err.abs().mean(),
                rmse=np.sqrt((err**2).mean()),
                bias=err.mean(),
                persistence_mae=pers,
                skill_vs_persistence=1 - err.abs().mean() / pers,
                coverage80=group.truth.between(group.q10, group.q90).mean(),
                width80=(group.q90 - group.q10).mean(),
                pinball=np.mean(pinball),
                pinball10=pinball[0],
                pinball50=pinball[1],
                pinball90=pinball[2],
                interval_score80=interval.mean(),
                lower_tail=(group.truth < group.q10).mean(),
                upper_tail=(group.truth > group.q90).mean(),
                climate_mae=climate,
                skill_vs_climate=1 - err.abs().mean() / climate,
                n_calendar_expected=expected,
                delta_mae_vs_persistence=delta.mean(),
                persistence_ci95_low=low,
                persistence_ci95_high=high,
            )
        )
    return pd.DataFrame(rows)
