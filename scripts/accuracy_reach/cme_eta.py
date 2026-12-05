"""Verify publication-gated CME arrival forecasts against observed Earth arrivals."""

import hashlib
import json

import numpy as np
import pandas as pd

from notebooks.workflows.solar_events.enlil_context_features import notifications
from .cme_sources import STORE
from .enlil import CUT, LEADS, ROOT

OUT = ROOT / "docs/accuracy/reach/cme"
HOUR = pd.Timedelta(hours=1)
NOAA = "WSA-ENLIL + Cone (NOAA/SWPC)"


def publications() -> tuple[dict, dict]:
    notices = {}
    audit = {}
    for directory, manifest in [
        (
            ROOT / "data/experiments/proswin_cme_v1/raw",
            ROOT / "data/experiments/proswin_cme_v1/download.json",
        ),
        (
            ROOT / "data/mnt/accuracy_reach/plasma/donki_notifications",
            ROOT / "data/mnt/accuracy_reach/plasma/donki_notifications/manifest.json",
        ),
    ]:
        hashes = json.loads(manifest.read_bytes())["files"]
        selected = set()
        for path in directory.glob("list-*.json"):
            if not "2023-12" <= path.stem[5:] <= "2026-12":
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
                raise ValueError(f"List checksum mismatch: {path}")
            for row in json.loads(path.read_bytes()):
                file = directory / f"notification-{row['id']}.json"
                if file.name in hashes and any(
                    e["type"] == "ENLIL" for e in row.get("linkedEvents", [])
                ):
                    selected.add(file)
        for file in sorted(selected):
            if hashlib.sha256(file.read_bytes()).hexdigest() != hashes[file.name]:
                raise ValueError(f"Publication checksum mismatch: {file}")
            records, _ = notifications([file])
            for r in records:
                if r["run_order"] and r["available"] < CUT:
                    notices.setdefault(r["event_id"], []).append(
                        (
                            r["run_order"],
                            r["available"],
                            r["arrival"],
                            file.name,
                            r["start"],
                        )
                    )
        audit[str(manifest.relative_to(ROOT))] = len(selected)
    return notices, audit


def scoreboard() -> tuple[dict, dict]:
    events = {}
    provider = {}
    manifest = json.loads((STORE / "inventory.json").read_bytes())
    for item in manifest:
        if not item["file"].startswith("scoreboard"):
            continue
        path = STORE / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path}")
        for event in json.loads(path.read_bytes()):
            key = event["cmeID"]
            if key in events and events[key] != event:
                raise ValueError(f"Conflicting Scoreboard event {key}")
            events[key] = event
    for key, event in events.items():
        for p in event["predictions"]:
            if p["predictedMethodName"] == NOAA and p.get("submissionTime"):
                issued = pd.Timestamp(p["submissionTime"])
                eta = (
                    pd.Timestamp(p["predictedArrivalTime"])
                    if p.get("predictedArrivalTime")
                    else None
                )
                if issued < CUT:
                    provider.setdefault(key, []).append((issued, eta))
    return events, provider


def evaluate() -> None:
    notices, audit = publications()
    events, swpc = scoreboard()
    # Current DONKI exports can contain revisions. Compare them to the published
    # notices for provenance, without using the revised values for issued ETAs.
    exports = set()
    for item in json.loads((STORE / "inventory.json").read_bytes()):
        if not item["file"].startswith("donki"):
            continue
        path = STORE / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path}")
        for r in json.loads(path.read_bytes()):
            if not r["modelCompletionTime"]:
                continue
            completed = pd.Timestamp(r["modelCompletionTime"])
            eta = (
                pd.Timestamp(r["estimatedShockArrivalTime"])
                if r["estimatedShockArrivalTime"]
                else None
            )
            for cme in r["cmeInputs"] or []:
                exports.add((cme["CMEID"], completed, eta))
    # This export serializes time to minutes; original issue and verification clocks retain seconds.
    historical = {
        (key, r[0][0].floor("min"), r[2].floor("min") if r[2] is not None else None)
        for key, values in notices.items()
        for r in values
    }
    by_arrival = {}
    for key, event in events.items():
        if event["arrivalTime"] and not event["noArrivalObserved"]:
            arrival = pd.Timestamp(event["arrivalTime"])
            if pd.Timestamp("2024-01-01", tz="UTC") <= arrival < CUT:
                by_arrival.setdefault(arrival, []).append(key)
    rows = []
    for observed, ids in sorted(by_arrival.items()):
        for lead in range(1, 97):
            cutoff = observed - lead * HOUR
            if cutoff.year != observed.year:
                continue
            forecasts = {"argus": [], "noaa": []}
            for key in ids:
                records = [
                    r
                    for r in notices.get(key, [])
                    if r[1] <= cutoff < r[4] + 168 * HOUR
                ]
                if records:
                    order, issued, eta, source, _ = max(
                        records, key=lambda r: (r[0], r[1], r[3])
                    )
                    if eta is not None and order[0] <= eta <= cutoff + 168 * HOUR:
                        forecasts["argus"].append((issued, eta, key, source))
                bulletins = [r for r in swpc.get(key, []) if r[0] <= cutoff]
                if bulletins:
                    issued, eta = max(bulletins, key=lambda r: r[0])
                    if eta is not None:
                        forecasts["noaa"].append((issued, eta, key, NOAA))
            item = dict(
                year=observed.year,
                observed=observed,
                cutoff=cutoff,
                lead_hours=lead,
                associated_cmes="|".join(sorted(ids)),
            )
            for name, candidates in forecasts.items():
                if candidates:
                    issued, eta, key, source = max(
                        candidates, key=lambda r: (r[0], r[2], r[3])
                    )
                    item.update(
                        {
                            name + "_error": (eta - observed) / HOUR,
                            name + "_issue": issued,
                            name + "_id": key,
                            name + "_source": source,
                        }
                    )
            rows.append(item)
    data = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    data.loc[data.lead_hours.isin(LEADS)].to_csv(OUT / "arrival_cases.csv", index=False)
    stats = []
    for (year, lead), group in data.groupby(["year", "lead_hours"]):
        pairs = group.dropna(subset=["argus_error", "noaa_error"])
        a, n = pairs.argus_error.abs(), pairs.noaa_error.abs()
        ci = (np.nan, np.nan)
        if len(pairs) >= 2:
            # One score per unique arrival. Nearby fronts can belong to the same disturbance.
            delta = (
                (a - n)
                .groupby(pairs.observed.dt.strftime("%G-%V"))
                .agg(["sum", "size"])
                .to_numpy()
            )
            if len(delta) >= 6:
                draw = np.random.default_rng(20261205).integers(
                    len(delta), size=(2000, len(delta))
                )
                ci = np.quantile(
                    delta[draw, 0].sum(axis=1) / delta[draw, 1].sum(axis=1),
                    [0.025, 0.975],
                )
        stats.append(
            dict(
                year=year,
                lead_hours=lead,
                arrivals=len(group),
                argus_n=group.argus_error.count(),
                argus_mae=group.argus_error.abs().mean(),
                argus_bias=group.argus_error.mean(),
                noaa_n=group.noaa_error.count(),
                noaa_mae=group.noaa_error.abs().mean(),
                pairs=len(pairs),
                argus_paired_mae=a.mean(),
                noaa_paired_mae=n.mean(),
                difference=(a - n).mean(),
                ci95_low=ci[0],
                ci95_high=ci[1],
            )
        )
    scores = pd.DataFrame(stats)
    scores.to_csv(OUT / "hourly_scores.csv", index=False, float_format="%.9g")
    scores.loc[scores.lead_hours.isin(LEADS)].to_csv(
        OUT / "scores.csv", index=False, float_format="%.6g"
    )
    # False alarms use catalogued launches explicitly closed as no arrival; unresolved or contradictory records excluded.
    disposition = []
    for key, event in events.items():
        launch = pd.Timestamp(event["observedTime"])
        if launch.year not in (2024, 2025, 2026) or launch + 168 * HOUR >= CUT:
            continue
        no_arrival = event["noArrivalObserved"]
        if no_arrival == bool(event["arrivalTime"]):
            continue
        boundary = (
            launch + 168 * HOUR if no_arrival else pd.Timestamp(event["arrivalTime"])
        )
        for name, active in [
            ("argus", [(v[1], v[2]) for v in notices.get(key, [])]),
            ("noaa", swpc.get(key, [])),
        ]:
            eligible = [
                (i, e)
                for i, e in active
                if launch <= i < boundary and e is not None and i <= e <= i + 168 * HOUR
            ]
            disposition.append(
                dict(
                    year=launch.year,
                    provider=name,
                    observed_hit=int(not no_arrival),
                    called=int(bool(eligible)),
                )
            )
    calls = pd.DataFrame(disposition)
    calls.groupby(["year", "provider", "observed_hit", "called"]).size().rename(
        "launches"
    ).reset_index().to_csv(OUT / "event_calls.csv", index=False)
    (OUT / "sources.json").write_text(
        json.dumps(
            dict(
                notification_files=audit,
                scoreboard_records=len(events),
                matched_arrival_times=len(by_arrival),
                published_event_run_etas=len(historical),
                also_in_donki_export=len(exports & historical),
                extra_months_sha256=hashlib.sha256(
                    (STORE / "inventory.json").read_bytes()
                ).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    evaluate()
