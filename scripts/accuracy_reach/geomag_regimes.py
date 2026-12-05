"""Score complete intervals by the Richardson–Cane classification of the verifying period."""

import numpy as np
import pandas as pd

from .geomag_ordinal import REPORT, ROOT, STORE
from .geomag_scores import paired_rows

CME = ROOT / "data/experiments/ambient-cme-speed-2026-11-26"
HOUR = pd.Timedelta(hours=1)


def regime_masks(
    frame: pd.DataFrame, phase: pd.DataFrame, target: str
) -> tuple[pd.Series, pd.Series, pd.Series]:
    step = 3 if target in ("kp", "ap") else 1
    span = 6 if target in ("bt", "bs") else 12
    times = pd.DatetimeIndex(frame.valid_time)
    bg = np.ones(len(frame), dtype=bool)
    for i in range(step):
        bg &= phase.background_eligible.reindex(times + i * HOUR).eq(True).to_numpy()
    ids = phase.icme_id.reindex(times).reset_index(drop=True)
    start = phase.start.reindex(times).reset_index(drop=True)
    arrival = (
        frame.valid_time.ge(start.dt.ceil("h"))
        & (frame.valid_time + step * HOUR).le(start + span * HOUR)
        & frame.issue_time.le(start)
    )
    return pd.Series(bg), arrival, ids


def run() -> None:
    phase = pd.read_parquet(CME / "hourly_phases.parquet")
    events = pd.read_parquet(
        CME / "events_richardson_cane.parquet", columns=["icme_id", "start"]
    )
    phase = phase.merge(
        events, on="icme_id", how="left", validate="many_to_one"
    ).set_index("valid_time")
    stats = []
    for year in (2024, 2025, 2026):
        for target in ("kp", "ap", "dst", "bt", "bs"):
            ordinal = target in ("kp", "ap")
            args = pd.read_parquet(
                STORE / f"{'ordinal' if ordinal else target}_{year}.parquet"
            )
            sources = {"argus": args}
            if ordinal:
                sources["swpc"] = pd.read_parquet(STORE / f"noaa_paired_{year}.parquet")
            if target == "bt":
                sources["enlil"] = pd.read_parquet(STORE / f"enlil_bt_{year}.parquet")
            for provider, table in sources.items():
                table = table.reset_index(drop=True)
                bg, onset, ids = regime_masks(table, phase, target)
                table["icme_id"] = ids
                for label, mask in [("background", bg), ("arrival", onset)]:
                    for h in sorted(args.lead_hours.unique()):
                        p = table[mask & table.lead_hours.eq(h)]
                        info = {
                            "test_year": year,
                            "target": target,
                            "lead_hours": int(h),
                            "regime": label,
                            "cohort": provider,
                            "n": len(p),
                            "events": p.icme_id.nunique()
                            if label == "arrival"
                            else np.nan,
                        }
                        q = p[target if ordinal else "truth"]
                        if provider == "argus":
                            rows = []
                            if target in ("kp", "ap", "dst"):
                                rows.append(
                                    {
                                        "metric": "mae",
                                        "argus": (
                                            p["median" if target == "kp" else "q50"] - q
                                        )
                                        .abs()
                                        .mean(),
                                    }
                                )
                            levels = (
                                (4, 5, 6)
                                if target == "kp"
                                else (5, 10, 15)
                                if target in ("bt", "bs")
                                else ()
                            )
                            for k in levels:
                                rows.append(
                                    {
                                        "metric": f"brier_ge{k}",
                                        "argus": (p[f"p{k}"] - q.ge(k)).pow(2).mean(),
                                    }
                                )
                        else:
                            comp = "noaa_" + target if ordinal else "bt"
                            if len(p):
                                rows = paired_rows(
                                    p,
                                    target,
                                    comp,
                                    p.icme_id if label == "arrival" else None,
                                )
                            else:
                                names = (
                                    ["mae"]
                                    if target == "ap"
                                    else ["mae", "brier_ge4", "brier_ge5", "brier_ge6"]
                                    if target == "kp"
                                    else ["brier_ge5", "brier_ge10", "brier_ge15"]
                                )
                                rows = [{"metric": name} for name in names]
                        stats.extend(info | row for row in rows)
    pd.DataFrame(stats).to_csv(REPORT / "regimes.csv", index=False, float_format="%.8g")


if __name__ == "__main__":
    run()
