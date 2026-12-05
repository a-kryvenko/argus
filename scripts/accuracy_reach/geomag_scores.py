"""Score scheduled geomagnetic products and pair with archived SWPC bulletins."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .geomag_noaa_collect import STORE as BULLETINS
from .geomag_ordinal import REPORT, STORE, bounds, recipe
from .plasma_data import interval

DATE = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}"


def bulletin(path: Path) -> pd.DataFrame:
    body = path.read_text(encoding="ascii", errors="replace")
    info = re.search(r":Issued:\s*(\d{4}\s+" + DATE + r"\s+\d{4})\s+UTC", body)
    issued = pd.to_datetime(info[1], format="%Y %b %d %H%M", utc=True)
    available = issued
    mirror = re.match(r"(\d{8}_\d{6})_", path.name)
    if mirror:
        available = max(
            issued, pd.to_datetime(mirror[1], format="%Y%m%d_%H%M%S", utc=True)
        )
    match = re.search(
        r"^\s*(" + DATE + r")\s+(" + DATE + r")\s+(" + DATE + r")\s*$",
        body,
        re.MULTILINE | re.IGNORECASE,
    )
    days = pd.date_range(issued.floor("D") - pd.Timedelta(days=2), periods=7, freq="D")
    labels = [" ".join(x.split()).title() for x in match.groups()]
    starts = [
        d
        for d in days
        if (d.strftime("%b"), d.day) == (labels[0][:3], int(labels[0][4:]))
    ]
    (base,) = starts
    dates = pd.date_range(base, periods=3)
    if any(
        (d.strftime("%b"), d.day) != (s[:3], int(s[4:]))
        for d, s in zip(dates, labels, strict=True)
    ):
        raise ValueError(f"Unexpected target dates in {path.name}")
    records = []
    for lo, hi, values in re.findall(
        r"^(\d\d)-(\d\d)UT\s+([^\n]+)", body, re.MULTILINE
    ):
        if int(hi) != (int(lo) + 3) % 24 or int(lo) % 3:
            raise ValueError(f"Invalid target hours in {path.name}")
        predictions = re.sub(r"\([^)]*\)", "", values).split()
        for d, k in zip(dates, predictions, strict=True):
            v = float(k)
            if not 0 <= v <= 9:
                raise ValueError(f"Invalid Kp forecast in {path.name}")
            records.append(
                (issued, available, d + pd.Timedelta(hours=int(lo)), v, path.name)
            )
    result = pd.DataFrame(
        records,
        columns=["noaa_issue", "available_at", "valid_time", "noaa_kp", "bulletin"],
    )
    if result.groupby("valid_time").noaa_kp.nunique().gt(1).any():
        raise ValueError(f"Conflicting tables in {path.name}")
    result = result.drop_duplicates("valid_time")
    if len(result) != 24 or result.valid_time.duplicated().any():
        raise ValueError(f"Incomplete Kp forecast in {path.name}")
    return result


def noaa_targets() -> pd.DataFrame:
    manifest = json.loads((BULLETINS / "manifest.json").read_text())
    expected = {entry["name"]: entry["sha256"] for entry in manifest}
    parts = []
    for name, digest in sorted(expected.items()):
        path = BULLETINS / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
        parts.append(bulletin(path))
    full = pd.concat(parts, ignore_index=True)
    conflicts = full.groupby(["noaa_issue", "valid_time"]).noaa_kp.nunique().gt(1)
    if conflicts.any():
        raise ValueError(
            "Different source forecasts share a bulletin timestamp and target"
        )
    full = full.sort_values(
        ["available_at", "noaa_issue", "valid_time"]
    ).drop_duplicates(["noaa_issue", "valid_time"])
    steps = np.rint(3 * full.noaa_kp).astype(int)
    full["noaa_ap"] = recipe(2026).AP_LEVELS[steps]
    # NOAA occasionally publishes off-grid decimal Kp; preserve those published values in MAE.
    full["noaa_kp_printed"] = full.noaa_kp
    canonical = (3 * full.noaa_kp - steps).abs() <= 0.011
    full.loc[canonical, "noaa_kp"] = steps[canonical] / 3
    unique = full.drop_duplicates("noaa_issue").set_index("noaa_issue")
    start, end = bounds(2024, "test")[0], bounds(2026, "test")[1]
    scheduled = (
        pd.Series(
            1,
            index=pd.date_range(
                start + pd.Timedelta(minutes=30), end, freq="12h", inclusive="left"
            ),
        )
        .resample("MS")
        .sum()
    )
    known = (
        unique.bulletin.resample("MS").count().reindex(scheduled.index, fill_value=0)
    )
    mirror = (
        unique.bulletin.str.match(r"^\d{8}_")
        .resample("MS")
        .sum()
        .reindex(scheduled.index, fill_value=0)
    )
    pd.DataFrame(
        {"expected_issues": scheduled, "archived_issues": known, "mirror_only": mirror}
    ).rename_axis("month_utc").to_csv(REPORT / "bulletin_coverage.csv")
    full.to_parquet(STORE / "noaa_targets.parquet", index=False)
    return full


def pair_noaa(cases: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    # 24 h permits a single missed semidiurnal release, before the next complete daily cycle.
    paired = (
        pd.merge_asof(
            cases.sort_values("issue_time"),
            targets.sort_values("available_at"),
            by="valid_time",
            left_on="issue_time",
            right_on="available_at",
            direction="backward",
            tolerance=pd.Timedelta(hours=24),
        )
        .dropna(subset=["noaa_kp"])
        .copy()
    )
    paired["noaa_age_hours"] = (
        paired.issue_time - paired.noaa_issue
    ).dt.total_seconds() / 3600
    paired = paired[paired.noaa_age_hours.between(0, 24)].copy()
    assert (paired.available_at <= paired.issue_time).all()
    assert (paired.issue_time <= paired.valid_time).all()
    return paired


def block_interval(clock: pd.Series, diff: np.ndarray) -> tuple[float, float]:
    clock = clock.reset_index(drop=True)
    years = pd.to_datetime(clock.dt.year.astype(str) + "-01-01", utc=True)
    groups = (clock - years) // pd.Timedelta(days=7)
    lo, hi, _ = interval(pd.Series(diff), groups)
    return lo, hi


def metrics(
    part: pd.DataFrame, target: str, climate: pd.Series
) -> tuple[list[dict], list[dict]]:
    rows, reliability = [], []
    ordinal = target in ("kp", "ap")
    y = part[target if ordinal else "truth"].to_numpy()
    baseline = part["persist_" + target if ordinal else "persistence"].to_numpy()
    if target in ("kp", "ap", "dst"):
        pred = part["median" if target == "kp" else "q50"].to_numpy()
        error = pred - y
        rows.append(
            {
                "metric": "point",
                "mae": np.abs(error).mean(),
                "rmse": np.sqrt(np.square(error).mean()),
                "bias": error.mean(),
                "climatology_mae": np.abs(y - climate.median()).mean(),
                "persistence_mae": np.nanmean(np.abs(baseline - y)),
                "persistence_n": np.isfinite(baseline).sum(),
            }
        )
    if target in ("ap", "dst"):
        q = part[["q10", "q50", "q90"]].to_numpy()
        if (np.diff(q, axis=1) < 0).any():
            raise ValueError("Crossing quantiles")
        e = y[:, None] - q
        pinball = np.maximum(
            e * np.array([0.1, 0.5, 0.9]), e * (np.array([0.1, 0.5, 0.9]) - 1)
        ).mean(axis=0)
        rows.append(
            {
                "metric": "interval80",
                "coverage80": ((y >= q[:, 0]) & (y <= q[:, 2])).mean(),
                "width80": (q[:, 2] - q[:, 0]).mean(),
                "pinball_q10": pinball[0],
                "pinball_q50": pinball[1],
                "pinball_q90": pinball[2],
            }
        )
    levels = (
        (4, 5, 6) if target == "kp" else (5, 10, 15) if target in ("bs", "bt") else ()
    )
    for level in levels:
        truth = y >= level
        prob = part[f"p{level}"].to_numpy()
        flag = prob >= 0.5
        assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
        tp, fp, fn = (
            (truth & flag).sum(),
            ((~truth) & flag).sum(),
            (truth & (~flag)).sum(),
        )
        b = np.isfinite(baseline)
        both = truth.any() and (~truth).any()
        rows.append(
            {
                "metric": f"ge{level}",
                "events": truth.sum(),
                "event_rate": truth.mean(),
                "brier": np.square(truth - prob).mean(),
                "climatology_brier": np.square(truth - climate.ge(level).mean()).mean(),
                "persistence_brier": np.square(
                    truth[b] - (baseline[b] >= level).astype(float)
                ).mean(),
                "persistence_n": b.sum(),
                "roc_auc": roc_auc_score(truth, prob) if both else np.nan,
                "average_precision": average_precision_score(truth, prob)
                if truth.any()
                else np.nan,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "far": fp / (tp + fp) if tp + fp else np.nan,
                "csi": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
            }
        )
        for band in range(10):
            mask = np.minimum((prob * 10).astype(int), 9) == band
            if mask.any():
                reliability.append(
                    {
                        "threshold": level,
                        "p_lower": band / 10,
                        "n": mask.sum(),
                        "mean_p": prob[mask].mean(),
                        "observed_rate": truth[mask].mean(),
                    }
                )
    return rows, reliability


def paired_rows(
    part: pd.DataFrame,
    target: str,
    comparator: str,
    event_blocks: pd.Series | None = None,
) -> list[dict]:
    truth = part[target if target in ("kp", "ap") else "truth"].to_numpy()
    ref = part[comparator].to_numpy()
    entries = []
    if target in ("kp", "ap"):
        pred = part["median" if target == "kp" else "q50"].to_numpy()
        entries.append(("mae", np.abs(pred - truth), np.abs(ref - truth)))
    for level in (4, 5, 6) if target == "kp" else (5, 10, 15) if target == "bt" else ():
        y = (truth >= level).astype(float)
        entries.append(
            (
                f"brier_ge{level}",
                (part[f"p{level}"].to_numpy() - y) ** 2,
                ((ref >= level).astype(float) - y) ** 2,
            )
        )
    rows = []
    for name, argus, noaa in entries:
        if event_blocks is None:
            lower, upper = block_interval(part.valid_time, argus - noaa)
        else:
            lower, upper, _ = interval(
                pd.Series(argus - noaa), event_blocks.reset_index(drop=True)
            )
        rows.append(
            {
                "metric": name,
                "argus": argus.mean(),
                "noaa": noaa.mean(),
                "delta_argus_minus_noaa": (argus - noaa).mean(),
                "ci95_low": lower,
                "ci95_high": upper,
            }
        )
    return rows


def run() -> None:
    REPORT.mkdir(exist_ok=True, parents=True)
    targets = noaa_targets()
    scores, calibration, comparisons = [], [], []
    for year in (2024, 2025, 2026):
        from forecast_core.inference.imf.features import build_imf_features

        from .geomag_hourly import test_archive

        raw, _ = test_archive(year - 2)
        training = raw[raw.index.year >= 2011].copy()
        _, imf_labels = build_imf_features(training)
        training[["bt", "bs"]] = imf_labels[["target_bt", "target_bs"]].to_numpy()
        for target in ("kp", "ap", "dst", "bt", "bs"):
            ordinal = target in ("kp", "ap")
            cases = pd.read_parquet(
                STORE / f"{'ordinal' if ordinal else target}_{year}.parquet"
            )
            assert not cases.duplicated(["issue_time", "valid_time"]).any()
            assert (
                (cases.valid_time - cases.issue_time).dt.total_seconds()
                == 3600 * cases.lead_hours
            ).all()
            if ordinal:
                paired = pair_noaa(cases, targets)
                if target == "kp":
                    paired.to_parquet(
                        STORE / f"noaa_paired_{year}.parquet", index=False
                    )
            for h, group in cases.groupby("lead_hours"):
                first, end = bounds(year, "test")
                delta = pd.Timedelta(hours=3 if ordinal else 1)
                expected = (
                    (
                        pd.date_range(first, end - delta, freq=delta)
                        - pd.Timedelta(hours=h)
                    )
                    >= first
                ).sum()
                key = {"test_year": year, "target": target, "lead_hours": int(h)}
                meta = dict(
                    **key,
                    n=len(group),
                    scheduled=int(expected),
                    first_valid=group.valid_time.min(),
                    last_valid=group.valid_time.max(),
                )
                historical = (
                    training[target].resample("3h").first()
                    if ordinal
                    else training[target]
                )
                rows, rel = metrics(group, target, historical.dropna())
                scores.extend(meta | row for row in rows)
                calibration.extend(key | row for row in rel)
                if ordinal:
                    p = paired[paired.lead_hours == h]
                    common = dict(
                        **key,
                        n=len(p),
                        argus_n=len(group),
                        first_valid=p.valid_time.min(),
                        last_valid=p.valid_time.max(),
                        noaa_age_median_h=p.noaa_age_hours.median(),
                        noaa_age_max_h=p.noaa_age_hours.max(),
                    )
                    comparisons.extend(
                        common | r for r in paired_rows(p, target, "noaa_" + target)
                    )
    pd.DataFrame(scores).to_csv(REPORT / "scores.csv", index=False, float_format="%.8g")
    pd.DataFrame(calibration).to_csv(
        REPORT / "reliability.csv", index=False, float_format="%.8g"
    )
    pd.DataFrame(comparisons).to_csv(
        REPORT / "paired_swpc.csv", index=False, float_format="%.8g"
    )


if __name__ == "__main__":
    run()
