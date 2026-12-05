"""Pair archived Colorado LiveDst runs with the annual Argus Dst replay at hourly cutoffs."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .enlil import CUT, ROOT, session

ARCHIVE = ROOT / "data/mnt/accuracy_reach/livedst"
REPORT = ROOT / "docs/accuracy/reach/geomag"
CASES = ROOT / "data/experiments/accuracy_reach/geomag"
START = pd.Timestamp("2024-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
QUARTER = HOUR / 4
API = "https://livedst-api.prod.swx-trec.com/livedst_model"
DESCRIPTION = (
    "https://raw.githubusercontent.com/SWxTREC/documentation/main/dst/model.md"
)
SPECIFICATION = "https://raw.githubusercontent.com/SWxTREC/documentation/main/dst/livedst-openapi.json"


def model_runs(start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    label = "%Y%m%dT%H%M" if start.minute or end.minute else "%Y%m%dT%H"
    name = f"{start.strftime(label)}-{end.strftime(label)}.json"
    path = ARCHIVE / name
    # The API filters by model-run hour, independent of the timestamps of the forecasts it returns.
    url = f"{API}?time%3E={start:%Y-%m-%dT%H:%M}:00&time%3C={end:%Y-%m-%dT%H:%M}:00"
    if not path.exists():
        response = session().get(url, timeout=90)
        response.raise_for_status()
        response.json()["predictions"]
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(response.content)
        tmp.replace(path)
    body = path.read_bytes()
    predictions = json.loads(body)["predictions"]
    count = (
        sum(p.startswith("pred_model") for p in predictions["parameters"])
        if predictions["data"]
        else 0
    )
    size = int((end.floor("h") - start.ceil("h")) / HOUR) + 1
    quarters = int((end - start) / QUARTER) + 1
    # Earlier cycles also emitted quarter-hour model runs, with quarter-hour target tags.
    # The report verifies only the hourly OMNI interval. Identify complete native grids
    # before assigning a run clock to each numbered column.
    subhour_targets = any(row[0] % 3_600_000 for row in predictions["data"])
    quarter_grid = count == quarters
    complete = quarter_grid or (count == size and not subhour_targets)
    item = {
        "file": name,
        "url": url,
        "sha256": hashlib.sha256(body).hexdigest(),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "runs": count,
        "leaf": count == 0 or complete,
        "step_minutes": 15 if quarter_grid else 60,
    }
    if count > quarters:
        raise ValueError(f"More model runs than query slots for {name}: {count}")
    if item["leaf"]:
        return [item]
    # The API omits missing run columns and numbers the others in reverse chronological order.
    # Split incomplete ranges to locate the missing hours unambiguously.
    if not start.minute and not end.minute and size > 1:
        split = start + (size // 2) * HOUR
        left = model_runs(start, split - HOUR)
        right = model_runs(split, end)
        gap = []
        if left[0]["runs"] + right[0]["runs"] < count:
            gap = model_runs(split - 3 * QUARTER, split - QUARTER)
        children = left + gap + right
    else:
        split = start + (quarters // 2) * QUARTER
        children = model_runs(start, split - QUARTER) + model_runs(split, end)
    if sum(r["runs"] for r in children if r["leaf"]) != count:
        raise ValueError(f"Subqueries disagree with the original run count for {name}")
    return [item, *children]


def collect() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name, url in [("model.md", DESCRIPTION), ("openapi.json", SPECIFICATION)]:
        path = ARCHIVE / name
        if not path.exists():
            response = session().get(url, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
    # Include the last prior-day run, which can still be available at the first test cutoff.
    days = pd.date_range(START - pd.Timedelta(days=1), CUT, freq="D", inclusive="left")
    windows = [
        window
        for day in days
        for window in [
            (day, day + 23 * HOUR),
            (day + 23 * HOUR + QUARTER, day + 24 * HOUR - QUARTER),
        ]
    ]
    with ThreadPoolExecutor(max_workers=5) as pool:
        batches = pool.map(lambda window: model_runs(*window), windows)
        records = [item for batch in batches for item in batch]
    inventory = {
        "description": DESCRIPTION,
        "specification": SPECIFICATION,
        "queries": records,
    }
    tmp = ARCHIVE / "manifest.tmp"
    tmp.write_text(json.dumps(inventory, indent=2) + "\n")
    tmp.replace(ARCHIVE / "manifest.json")
    print(
        f"Archived {sum(r['runs'] for r in records if r['leaf'])} runs in {len(records)} queries.",
        flush=True,
    )


def read_predictions() -> pd.DataFrame:
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())
    pieces = []
    for item in manifest["queries"]:
        path = ARCHIVE / item["file"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        if not item["leaf"] or not item["runs"]:
            continue
        p = json.loads(raw)["predictions"]
        if p["metadata"]["time"]["units"] != "milliseconds since 1970-01-01":
            raise ValueError(f"Unexpected time units in {path}")
        values = np.asarray(p["data"], dtype=float)
        names = p["parameters"]
        times = pd.to_datetime(values[:, names.index("time")], unit="ms", utc=True)
        if not times.is_unique or not times.is_monotonic_increasing:
            raise ValueError(f"Invalid target-hour index in {path}")
        start, end = pd.Timestamp(item["start"]), pd.Timestamp(item["end"])
        times_ns = times.as_unit("ns").asi8
        last_run = end if item["step_minutes"] == 15 else end.floor("h")
        for model in range(item["runs"]):
            run = last_run - pd.Timedelta(minutes=model * item["step_minutes"])
            key, sd = f"pred_model{model}", f"std_model{model}"
            if run < start or p["metadata"][key]["units"] != "nT":
                raise ValueError(f"Invalid run metadata in {path}")
            pred = values[:, names.index(key)]
            valid = np.isfinite(pred) & (
                pred != float(p["metadata"][key]["missing_value"])
            )
            if not valid.any():
                continue
            positions = np.flatnonzero(valid)
            origin = times[positions[0]]
            target_times = times_ns[positions]
            if ((target_times - origin.value) % HOUR.value).any():
                raise ValueError(f"Inconsistent target interval in {path} {model}")
            if origin != origin.floor("h"):
                continue
            if (
                values[positions[0], names.index(sd)] != 0
                or origin > run
                or times[positions[-1]] > origin + 6 * HOUR
            ):
                raise ValueError(
                    f"Unrecognized forecast window in {path} {model}: {origin} / {run}"
                )
            # pred_hr0 is the Kyoto input. Even the newest numerical result is produced at :45.
            # At any whole-hour decision, the first usable cutoff for this run is the next hour.
            ready_at = run.floor("h") + HOUR
            mask = valid & (times_ns > ready_at.value)
            if mask.any():
                pieces.append(
                    pd.DataFrame(
                        {
                            "run_hour": run,
                            "ready_at": ready_at,
                            "input_hour": origin,
                            "valid_time": times[mask],
                            "livedst": pred[mask],
                        }
                    )
                )
    forecasts = pd.concat(pieces, ignore_index=True)
    if forecasts.duplicated(["run_hour", "valid_time"]).any():
        raise ValueError("Duplicate LiveDst issue/target")
    return forecasts


def score() -> None:
    from .geomag_hourly import forecast

    forecasts = read_predictions().sort_values(["ready_at", "run_hour"])
    # Forecasts with older inputs may end earlier; choose the latest eligible run for each target.
    native = pd.read_csv(REPORT / "hourly_curves.csv").query('target == "dst"')
    results = []
    for year in (2024, 2025, 2026):
        cases = forecast("dst", year, tuple(range(1, 7))).sort_values("issue_time")
        for lead, group in cases.groupby("lead_hours"):
            row = native.loc[native.year.eq(year) & native.lead_hours.eq(lead)].iloc[0]
            np.testing.assert_equal(len(group), row.argus_n)
            np.testing.assert_allclose(
                (group.q50 - group.truth).abs().mean(), row.argus, rtol=1e-8
            )
        matched = pd.merge_asof(
            cases,
            forecasts,
            left_on="issue_time",
            right_on="ready_at",
            by="valid_time",
            direction="backward",
        ).dropna(subset=["livedst"])
        if (matched.ready_at > matched.issue_time).any() or (
            matched.valid_time - matched.input_hour > 6 * HOUR
        ).any():
            raise ValueError("Ineligible model run")
        ledger = matched[
            [
                "issue_time",
                "valid_time",
                "lead_hours",
                "truth",
                "q50",
                "run_hour",
                "ready_at",
                "input_hour",
                "livedst",
            ]
        ]
        ledger.to_parquet(CASES / f"livedst_paired_{year}.parquet", index=False)
        scores = (
            matched.assign(
                argus_paired=(matched.q50 - matched.truth).abs(),
                livedst_paired=(matched.livedst - matched.truth).abs(),
            )
            .groupby("lead_hours")
            .agg(
                paired_n=("truth", "size"),
                argus_paired=("argus_paired", "mean"),
                livedst_paired=("livedst_paired", "mean"),
            )
            .reindex(range(1, 97))
        )
        scores["paired_n"] = scores.paired_n.fillna(0).astype(int)
        results.append(scores.reset_index().assign(year=year))
        print(year, scores.head(6).to_string(), flush=True)
    pd.concat(results).to_csv(
        REPORT / "livedst_curve.csv",
        columns=["year", "lead_hours", "paired_n", "argus_paired", "livedst_paired"],
        index=False,
        float_format="%.9g",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "score"])
    args = parser.parse_args()
    if args.stage == "collect":
        collect()
    else:
        score()
