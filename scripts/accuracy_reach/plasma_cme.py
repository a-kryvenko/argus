"""Rolling verification of the deployed CME-window correction to the regular speed product."""

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from forecast_core.solar_events.cme_speed import arrival_window_weight
from forecast_core.solar_events.speed_model import predict_parameters
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from notebooks.workflows.revalidation.temperature import vector_history
from notebooks.workflows.solar_events.enlil_context_features import notifications

from . import plasma_dlinear
from .plasma import SPEED_RELEASE, THRESHOLDS, archived_wind, speed_calibration, weight
from .plasma_cme_collect import CACHE
from .plasma_compare import CME, ENLIL
from .plasma_data import (
    HOUR,
    LEADS,
    OUT,
    ROOT,
    STORE,
    digest,
    interval,
    jan,
    observations,
    scientific_wind,
)

DATASET = ROOT / "data/experiments/enlil_events_v2/dataset.parquet"
ARCHIVE = ROOT / "data/experiments/proswin_cme_v1"
RELEASE = ROOT / "data/models/argus-cme-speed-v2.joblib"
KEYS = ["issue_time", "valid_time", "lead_hours"]


def vintage(year: int, *, audit_refit: bool = False) -> tuple[dict, dict]:
    if year == 2026 and not audit_refit:
        frozen = joblib.load(RELEASE)
        return frozen, {
            "frozen_sha256": digest(RELEASE),
            "training_audit": frozen["training_audit"],
        }
    data = pd.read_parquet(DATASET)
    parts = []
    year_start, split, finish = (
        jan(year - 1),
        pd.Timestamp(year - 1, 7, 1, tz="UTC"),
        jan(year),
    )
    for stage, (start, end) in enumerate(
        [(jan(2014), year_start), (year_start, split), (split, finish)]
    ):
        part = data.loc[
            data.issue_time.ge(start)
            & data.issue_time.lt(end)
            & data.label_available_at.lt(end)
        ].copy()
        parts.append(part.assign(stage=stage))
    allparts = pd.concat(parts)
    shared = allparts.groupby("group").stage.nunique().gt(1)
    shared_cme = allparts.groupby("event_id").stage.nunique().gt(1)
    valid = ~allparts.group.isin(shared[shared].index) & ~allparts.event_id.isin(
        shared_cme[shared_cme].index
    )
    use = allparts.loc[valid & allparts.hit.eq(1)]
    early = use.issue_time.le(use.arrival - 12 * HOUR)
    cal = (
        use.loc[use.stage.eq(1) & early]
        .sort_values("issue_time")
        .drop_duplicates("group")
    )
    # The release calibrates ETA bounds only on first eligible hit notices. Peak selection
    # first chooses one row from all eligible notices per physical shock, then drops missing labels.
    offsets = cal.arrival_delta.quantile([0.1, 0.9]).to_list()
    tr = use.loc[use.stage.eq(0) & use.v_peak.notna()]
    ca = cal.dropna(subset=["v_peak"])
    va = (
        use.loc[use.stage.eq(2) & early]
        .sort_values("issue_time")
        .drop_duplicates("group")
        .dropna(subset=["v_peak"])
    )
    if tr.group.nunique() < 20 or min(len(ca), len(va)) < 5:
        raise ValueError(f"Insufficient early CME groups in {year}")
    features = [
        field for field in tr if field.startswith("x_") and field != "x_proswin"
    ]
    trained, losses = {}, {}
    for kind in ("ridge", "lightgbm"):
        for factor in (1, 5):
            model = (
                make_pipeline(
                    SimpleImputer(add_indicator=True, keep_empty_features=True),
                    StandardScaler(),
                    Ridge(alpha=30.0),
                )
                if kind == "ridge"
                else lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=120,
                    learning_rate=0.035,
                    num_leaves=7,
                    max_depth=3,
                    min_child_samples=12,
                    reg_lambda=10.0,
                    n_jobs=2,
                    verbosity=-1,
                    random_state=42,
                    deterministic=True,
                    force_col_wise=True,
                )
            )
            # Original peak objective gives fast and ordinary shocks equal weight when selecting a candidate.
            weights = (
                np.where(tr.v_peak.ge(700.0), factor, 1.0)
                / tr.groupby("group").group.transform("size").to_numpy()
            )
            fit_kw = {
                "ridge__sample_weight" if kind == "ridge" else "sample_weight": weights
            }
            model.fit(tr[features].astype("float32"), np.log1p(tr.v_peak), **fit_kw)
            pred = np.maximum(
                np.expm1(
                    np.clip(model.predict(va[features].astype("float32")), -10, 10)
                ),
                0,
            )
            high = va.v_peak.ge(700.0)
            err = np.abs(va.v_peak - pred)
            name = f"{kind}_{factor}"
            losses[name] = np.mean([err[m].mean() for m in (high, ~high) if m.any()])
            trained[name] = model
    choice = min(losses, key=losses.get)
    picked = trained[choice]
    residual = ca.v_peak - np.maximum(
        np.expm1(np.clip(picked.predict(ca[features].astype("float32")), -10, 10)), 0
    )
    out = dict(
        peak={"model": picked, "offsets": residual.quantile([0.1, 0.9]).to_list()},
        features=features,
        timing_offsets_hours=offsets,
    )
    if not audit_refit:
        joblib.dump(out, STORE / f"cme_peak_{year}.joblib")
    return out, dict(
        train_groups=tr.group.nunique(),
        calibration_groups=len(ca),
        selection_groups=len(va),
        last_train_label=str(tr.label_available_at.max()),
        last_cal_label=str(ca.label_available_at.max()),
        last_select_label=str(va.label_available_at.max()),
        selected=choice,
        selection_loss=losses,
        timing_offsets_hours=offsets,
        mode="without_PROSWIN",
    )


def publications() -> tuple[list, dict]:
    own = json.loads((ARCHIVE / "download.json").read_text())["files"]
    new = json.loads((CACHE / "manifest.json").read_text())["files"]
    paths = {}
    for loc, manifest in ((ARCHIVE / "raw", own), (CACHE, new)):
        for name, checksum in manifest.items():
            if not name.startswith("list-") or name < "list-2023-12":
                continue
            path = loc / name
            if digest(path) != checksum:
                raise ValueError(name)
            for row in json.loads(path.read_text()):
                if (
                    row.get("catalog") == "M2M_CATALOG"
                    and any(e["type"] == "ENLIL" for e in row.get("linkedEvents", []))
                    and any(e["type"] == "CME" for e in row.get("linkedEvents", []))
                ):
                    detail = (
                        f"notification-{row['nuggetID']}-{row['nuggetVersionID']}.json"
                    )
                    path = loc / detail
                    if digest(path) != manifest[detail]:
                        raise ValueError(detail)
                    paths[path.name] = path
    rows, audit = notifications(sorted(paths.values()))
    return [r for r in rows if r["run_order"] is not None], audit


def centers(
    speed: pd.Series, year: int, dates: pd.DatetimeIndex, bundle: dict
) -> np.ndarray:
    if year == 2026:
        b = bundle["feature_models"]["dlinear_v"]["bundle"]
        mean, scale = b["settings"]["mean"][0], b["settings"]["std"][0]
        w, bias = b["weights"][:96], b["bias"][:96]
    else:
        b = joblib.load(STORE / f"speed_dlinear_{year}.joblib")
        mean, scale = b["mean"], b["scale"]
        w = np.stack([b["params"][h][0] for h in range(1, 97)])
        bias = np.array([b["params"][h][1] for h in range(1, 97)])
    mean, scale = np.float32(mean), np.float32(scale)
    x = (plasma_dlinear.histories(speed, dates).astype("float32") - mean) / scale
    return np.maximum((x @ np.asarray(w, dtype=float).T + bias) * scale + mean, 0.0)


def full_background(
    year: int, raw: pd.DataFrame, dates: pd.DatetimeIndex, native: pd.DataFrame
) -> np.ndarray:
    wrapper = joblib.load(SPEED_RELEASE) if year == 2026 else {}
    matrix = centers(raw.v, year, dates, wrapper)
    if year == 2024:
        return matrix
    if year == 2026:
        weights = wrapper["blend_weights"]
    else:
        cal = pd.date_range(jan(2024), jan(2025) - HOUR, freq="h")
        base = centers(raw.v, year, cal, wrapper)
        sci = scientific_wind()
        weights = []
        for i in range(96):
            targets = cal + (i + 1) * HOUR
            eligible = targets + HOUR <= jan(2025)
            weights.append(
                weight(
                    raw.v.reindex(targets[eligible]).to_numpy(),
                    base[eligible, i],
                    sci.reindex(targets[eligible]).to_numpy(),
                )
                if i < 47
                else 0.5
            )
    for i in range(95):
        obs = native.reindex(dates + (i + 1) * HOUR)
        active = obs.available.le(pd.Series(dates, index=obs.index)).to_numpy()
        matrix[active, i] = (1 - weights[i]) * matrix[active, i] + weights[
            i
        ] * obs.value.to_numpy()[active]
    return matrix


def event_correction(
    year: int,
    raw: pd.DataFrame,
    records: list,
    native: pd.DataFrame,
    bundle: dict,
    dates: pd.DatetimeIndex,
    base: np.ndarray,
    leads: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return increments and issuance flags for the specified hours of each 96-hour forecast."""
    history = vector_history(raw[["v", "t", "n"]]).reindex(dates)
    offers = []
    booked = np.zeros(len(dates), bool)
    hit = np.zeros(len(dates), bool)
    known = {}
    recs = [r for r in records if r["available"] >= dates[0] - 168 * HOUR]
    idx = 0
    for pos, issue in enumerate(dates):
        while idx < len(recs) and recs[idx]["available"] <= issue:
            r = recs[idx]
            idx += 1
            if (
                r["event_id"] not in known
                or r["run_order"] >= known[r["event_id"]]["run_order"]
            ):
                known[r["event_id"]] = r
        known = {k: r for k, r in known.items() if issue < r["start"] + 168 * HOUR}
        booked[pos] = bool(known)
        for r in known.values():
            a = r["arrival"]
            if a is None or a < r["completion"] or a > issue + 168 * HOUR:
                continue
            hit[pos] = True
            if not np.isfinite(base[pos, 0]) or not np.isfinite(
                history.v_speed.iloc[pos]
            ):
                continue
            eta = (a - issue) / HOUR
            ref = np.interp(
                eta,
                np.arange(1, 97),
                base[pos],
                left=base[pos, 0],
                right=history.v_speed.iloc[pos],
            )
            offers.append(
                dict(
                    pos=pos,
                    issue=issue,
                    event_id=r["event_id"],
                    a=a,
                    ref=ref,
                    x_initial_speed=r["speed"],
                    x_eta=eta,
                    x_duration=r["duration"],
                    x_glancing=r["glancing"],
                    x_minor=r["minor"],
                    x_age=(issue - r["start"]) / HOUR,
                    x_completion_age=(issue - r["completion"]) / HOUR,
                )
            )
    cases = pd.DataFrame(offers)
    deltas = np.zeros((len(dates), len(leads)))
    active = deltas.astype(bool)
    if not cases.empty:
        hist = history.reindex(cases.issue)
        hist.columns = ["x_" + s for s in hist.columns]
        hist.index = cases.index
        features = pd.concat([cases, hist], axis=1)
        features["x_proswin"] = np.nan
        if year == 2026:
            nr = native.reindex(pd.DatetimeIndex(cases.a.dt.round("h"))).reset_index(
                drop=True
            )
            features["x_proswin"] = nr.value.where(nr.available.le(cases.issue))
            cases["peak"] = predict_parameters(bundle, features.to_dict("records")).peak
        else:
            cases["peak"] = np.clip(
                np.expm1(
                    np.clip(
                        bundle["peak"]["model"].predict(
                            features[bundle["features"]].astype("float32")
                        ),
                        -10,
                        10,
                    )
                ),
                0,
                3000,
            )
        lo, hi = bundle["timing_offsets_hours"]
        hrs = np.asarray(leads)
        d = hrs[None, :] - cases.x_eta.to_numpy()[:, None]
        left = max(1.0, -min(lo, 0))
        right = max(1.0, max(hi, 0) + 12.0)
        rise = np.clip(1 + d / left, 0, 1)
        fall = np.clip(d / right, 0, 1)
        w = np.where(
            d < 0, np.sqrt(rise * (2 - rise)), np.sqrt((1 - fall) * (1 + fall))
        )
        for i in np.linspace(0, len(cases) - 1, 10, dtype=int):
            r = cases.iloc[i]
            c = pd.DatetimeIndex(r.issue + pd.to_timedelta(hrs, unit="h"))
            np.testing.assert_allclose(
                w[i],
                arrival_window_weight(
                    c,
                    r.a,
                    r.a + min(lo, 0) * HOUR,
                    r.a + max(hi, 0) * HOUR,
                    12.0,
                    profile="circular",
                ),
                atol=2e-6,
            )
        positions = cases.pos.to_numpy()
        point = base[positions][:, hrs - 1]
        ref = cases.ref.to_numpy()[:, None]
        additions = w * np.maximum(
            cases.peak.to_numpy()[:, None] - np.maximum(point, ref), 0
        )
        np.maximum.at(deltas, positions, additions)
        np.logical_or.at(active, positions, w > 0)
    return deltas, active, booked, hit


def apply_correction(
    year: int, raw: pd.DataFrame, records: list, native: pd.DataFrame, bundle: dict
) -> pd.DataFrame:
    original = pd.read_parquet(STORE / f"v_{year}.parquet")
    dates = pd.DatetimeIndex(original.issue_time.unique()).sort_values()
    base = full_background(year, raw, dates, native)
    np.testing.assert_allclose(
        base[
            dates.get_indexer(original.issue_time), original.lead_hours.to_numpy() - 1
        ],
        original.q50,
        atol=0.0002,
        rtol=0,
        equal_nan=True,
    )
    deltas, active, booked, hit = event_correction(
        year, raw, records, native, bundle, dates, base, LEADS
    )
    ri = dates.get_indexer(original.issue_time)
    ci = pd.Index(LEADS).get_indexer(original.lead_hours)
    original["increment"] = deltas[ri, ci]
    original["eta_active"] = active[ri, ci]
    original["published_run"] = booked[ri]
    original["published_hit"] = hit[ri]
    original["corrected"] = original.q50 + original.increment
    release = joblib.load(SPEED_RELEASE) if year == 2026 else None
    sci = scientific_wind()
    for lead in LEADS:
        _, fallback, blend = speed_calibration(raw, year, lead, release, sci)
        for valid, samples in [
            (original["mode"].eq("fallback"), fallback),
            (original["mode"].ne("fallback"), blend),
        ]:
            mask = original.lead_hours.eq(lead) & valid & original.q50.notna()
            for k in THRESHOLDS:
                before = 1 - np.searchsorted(
                    samples, k - original.loc[mask, "q50"], side="left"
                ) / len(samples)
                np.testing.assert_array_equal(original.loc[mask, f"p{k}"], before)
                original.loc[mask, f"cme_p{k}"] = 1 - np.searchsorted(
                    samples, k - original.loc[mask, "corrected"], side="left"
                ) / len(samples)
    return original


def score(year: int, frame: pd.DataFrame, noaa: pd.DataFrame | None) -> list[dict]:
    data = frame.dropna(subset=["truth", "corrected"])
    phases = pd.read_parquet(
        CME / "hourly_phases.parquet",
        columns=["valid_time", "icme_id", "background_eligible"],
    )
    events = pd.read_parquet(
        CME / "events_richardson_cane.parquet", columns=["icme_id", "start"]
    )
    data = data.merge(
        phases.merge(events, on="icme_id", how="left", validate="many_to_one"),
        on="valid_time",
        how="left",
        validate="many_to_one",
    )
    if noaa is not None:
        data = data.merge(noaa, on=KEYS, validate="one_to_one").dropna(subset=["v"])
    results = []
    for h in LEADS:
        f = data.loc[data.lead_hours.eq(h)]
        arrival = (
            f.valid_time.ge(f.start.dt.ceil("h"))
            & (f.valid_time + HOUR).le(f.start + 6 * HOUR)
            & f.issue_time.le(f.start)
        )
        for regime, part in [
            ("all", f),
            ("expected_window", f.loc[f.eta_active]),
            ("background", f.loc[f.background_eligible.eq(True)]),
            ("arrival", f.loc[arrival]),
        ]:
            err = part.corrected - part.truth
            base = part.q50 - part.truth
            blocks = (
                part.icme_id
                if regime == "arrival"
                else (part.valid_time - jan(year)) // (7 * 24 * HOUR)
            )
            row = dict(
                year=year,
                lead_hours=h,
                regime=regime,
                n=len(part),
                published_run=int(part.published_run.sum()),
                published_hit=int(part.published_hit.sum()),
                within_window=int(part.eta_active.sum()),
                corrected_n=int(part.increment.gt(0).sum()),
                mae=err.abs().mean(),
                baseline_mae=base.abs().mean(),
                rmse=np.sqrt(err.pow(2).mean()),
                coverage80=(
                    part.truth.ge(part.q10 + part.increment)
                    & part.truth.le(part.q90 + part.increment)
                ).mean(),
            )
            low, high = part.q10 + part.increment, part.q90 + part.increment
            row.update(
                bias=err.mean(),
                width80=(high - low).mean(),
                miss_low=(part.truth < low).mean(),
                miss_high=(part.truth > high).mean(),
                interval_score80=(
                    high
                    - low
                    + 10 * (low - part.truth).clip(lower=0)
                    + 10 * (part.truth - high).clip(lower=0)
                ).mean(),
            )
            for quantile, values in [(0.1, low), (0.5, part.corrected), (0.9, high)]:
                diff = part.truth - values
                row[f"pinball_q{int(quantile * 100)}"] = np.maximum(
                    quantile * diff, (quantile - 1) * diff
                ).mean()
            ref = base
            if noaa is not None:
                ref = part.v - part.truth
                row.update(
                    noaa_mae=ref.abs().mean(),
                    noaa_runs=part.run.nunique(),
                    noaa_run_age_h_median=(
                        (part.issue_time - part.created_at) / HOUR
                    ).median(),
                )
            delta = err.abs() - ref.abs()
            row["delta_mae"] = delta.mean()
            row["lo95"], row["hi95"], row["blocks"] = interval(delta, blocks)
            for k in THRESHOLDS:
                y = part.truth.ge(k).astype(float)
                cme_loss = (part[f"cme_p{k}"] - y).pow(2)
                ref_loss = (
                    (part[f"p{k}"] - y).pow(2)
                    if noaa is None
                    else (part.v.ge(k).astype(float) - y).pow(2)
                )
                row[f"positives_{k}"] = int(y.sum())
                row[f"brier_{k}"] = cme_loss.mean()
                row[f"ref_brier_{k}"] = ref_loss.mean()
                if noaa is not None:
                    row[f"lo95_brier_{k}"], row[f"hi95_brier_{k}"], _ = interval(
                        cme_loss - ref_loss, blocks
                    )
            results.append(row)
    return results


def run(paired: bool) -> None:
    if paired:
        noaa = pd.read_parquet(ENLIL, columns=[*KEYS, "v", "run", "created_at"])
        rows = []
        for year in (2024, 2025, 2026):
            rows.extend(
                score(year, pd.read_parquet(STORE / f"cme_{year}.parquet"), noaa)
            )
        pd.DataFrame(rows).to_csv(
            OUT / "cme_paired.csv", index=False, float_format="%.9g"
        )
        return
    recs, audit = publications()
    raw = observations()
    nt = (
        archived_wind()
        .drop_duplicates("valid_time", keep="first")
        .set_index("valid_time")
    )
    fits = {}
    rows = []
    for year in (2024, 2025, 2026):
        bundle, fits[year] = vintage(year)
        frame = apply_correction(year, raw, recs, nt, bundle)
        frame.to_parquet(STORE / f"cme_{year}.parquet", index=False)
        rows.extend(score(year, frame, None))
        print("CME", year, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cme_scores.csv", index=False, float_format="%.9g")
    (OUT / "cme_provenance.json").write_text(
        json.dumps(
            {
                "vintages": fits,
                "notification_parse_audit": audit,
                "original_notifications_manifest": digest(ARCHIVE / "download.json"),
                "extension_manifest": digest(CACHE / "manifest.json"),
                "training_rows_file": digest(DATASET),
                "arc": "Positive excess above same-issue baseline at target and arrival, circular window to late+12h. Max across timely single-CME hits. Only peak and ETA offsets enter this public integrated curve.",
                "clock": "Max of historical publication and submission; excludes children made after publication. Archived no-hit retracts previous run. Unknown archive stream leaves operational background intact. Fast-L1 excluded.",
                "vintages_limits": "2024 and 2025 use vintage missing-PROSWIN CME head because upstream model was trained through June 2024; scientific training features before that use retrospective CV. In 2026 the full registered peak head is used on timely exact native records at arrival, with its released inference fallback otherwise.",
            },
            indent=2,
            default=str,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paired", action="store_true")
    run(p.parse_args().paired)
