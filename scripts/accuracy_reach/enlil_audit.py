"""Audit the archived NOAA forecasts and the final exact-lead issue/target join."""

import hashlib
import json
import re
from collections import Counter

import pandas as pd

from .enlil import CUT, LEADS, ROOT, STORE


def audit() -> None:
    compact = STORE / "compact_inventory.json"
    full = STORE / "tar_inventory_all.json"
    tar = json.loads(full.read_bytes())
    direct = json.loads(compact.read_bytes())["runs"]
    tar_ids = {
        (r["key"][10:18], int(re.search(r"mrid(\d+)", r["key"], re.I)[1])): r["sha256"]
        for r in tar["runs"]
    }
    overlap = []
    for r in direct:
        key = (r["key"][10:18], int(re.search(r"_(\d+)/", r["key"])[1]))
        if key in tar_ids:
            overlap.append(tar_ids[key] == r["sha256"])
    if not all(overlap) or len(tar["runs"]) + len(tar["failures"]) != tar["listed"]:
        raise ValueError("ENLIL member or inventory verification failed")
    runs = pd.read_parquet(STORE / "runs_hourly.parquet")
    forecast = pd.read_parquet(STORE / "hourly.parquet")
    if (forecast.ready_at > forecast.issue_time).any() or (
        forecast.valid_time >= CUT
    ).any():
        raise ValueError("Clock violation")
    if (
        not ((forecast.valid_time - forecast.issue_time) / pd.Timedelta(hours=1))
        .eq(forecast.lead_hours)
        .all()
    ):
        raise ValueError("Incorrect lead")
    if (
        set(forecast.lead_hours) != set(LEADS)
        or forecast.duplicated(["valid_time", "issue_time"]).any()
    ):
        raise ValueError("Incorrect target or lead grid")
    # Triangle inequality for |mean B| and mean |B|, allowing float32 evaluation error.
    if (forecast.bt_vector > forecast.bt + 1e-4).any():
        raise ValueError("Invalid averaging of ENLIL magnetic vectors")
    summary = {
        "compact_objects": len(direct),
        "full_archives_listed": tar["listed"],
        "full_archives_recovered": len(tar["runs"]),
        "recovery_failures": tar["failures"],
        "identical_sha256_in_both_layouts": sum(overlap),
        "dual_layout_pairs": len(overlap),
        "compact_by_directory_year": Counter(r["key"][10:14] for r in direct),
        "full_by_directory_year": Counter(r["key"][10:14] for r in tar["runs"]),
        "suffix_sizes_MiB": Counter(r["suffix_bytes"] // 1024**2 for r in tar["runs"]),
        "issued_candidates_with_future_hours": runs.run.nunique(),
        "per_year_and_lead": [
            dict(
                year=int(y),
                lead_hours=int(h),
                n=len(g),
                runs=g.run.nunique(),
                first_target=str(g.valid_time.min()),
                last_target=str(g.valid_time.max()),
                median_run_age_at_issue_h=round(
                    float(
                        ((g.issue_time - g.created_at) / pd.Timedelta(hours=1)).median()
                    ),
                    2,
                ),
            )
            for (y, h), g in forecast.groupby(
                [forecast.valid_time.dt.year, "lead_hours"]
            )
        ],
        "sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                compact,
                full,
                STORE / "hourly.parquet",
                STORE / "runs_hourly.parquet",
            ]
        },
    }
    (ROOT / "docs/accuracy/reach/enlil_sources.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    audit()
