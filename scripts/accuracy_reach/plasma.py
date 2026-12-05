"""REACH rolling-origin verification of regular near-Earth plasma forecasts."""

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from forecast_core.inference.plasma.density.recent import RecentPlasmaDensityQuantileFS
from forecast_core.inference.plasma.temperature.proswin import FEATURES
from sklearn.metrics import average_precision_score, roc_auc_score

from notebooks.workflows.revalidation import density_recent, temperature

from . import plasma_dlinear
from .plasma_data import (
    FILL,
    HOUR,
    LEADS,
    OUT,
    ROOT,
    STORE,
    interval,
    jan,
    observations,
    scientific_wind,
    target_frame,
)

THRESHOLDS = (450, 500, 600)
SPEED_RELEASE = ROOT / "data/models/argus-plasma-speed-proswin-2026-v3.joblib"
TEMP_RELEASE = ROOT / "data/models/argus-plasma-temperature-proswin-v1.joblib"
DENSITY_RELEASE = ROOT / "configs/models/solar-wind-density.json"
SHADOW = ROOT / "data/experiments/proswin_shadow_2025_2026_v1/predictions.csv"
CLOCK = ROOT / "data/experiments/kp_background_v2/encoder_source/publication.csv"
ISSUED = (
    ROOT
    / "data/experiments/speed_background_v1/final_blend/issued_autumn/issued_records.parquet"
)


def archived_wind() -> pd.DataFrame:
    predictions = pd.read_csv(
        SHADOW, usecols=["valid_time", "prediction", "image_slot", "status"]
    )
    predictions = predictions.loc[
        predictions.status.eq("predicted") & predictions.prediction.gt(0)
    ].copy()
    predictions["valid_time"] = pd.to_datetime(predictions.valid_time, utc=True)
    slots = pd.to_datetime(predictions.image_slot, utc=True)
    if not (predictions.valid_time - slots).eq(96 * HOUR).all():
        raise ValueError("Invalid native horizon")
    clocks = pd.read_csv(CLOCK)
    for key in ["created_at", "last_modified", "observed_at"]:
        clocks[key] = pd.to_datetime(clocks[key], utc=True, format="mixed")
    if clocks[["created_at", "last_modified", "observed_at"]].isna().any().any():
        raise ValueError("Incomplete timestamp in archived image receipts")
    clocks["available"] = pd.concat(
        [clocks.created_at, clocks.last_modified, clocks.observed_at + 2 * HOUR], axis=1
    ).max(axis=1)
    pairs = clocks.groupby("valid").agg(
        channels=("channel", "nunique"), available=("available", "max")
    )
    good = clocks.quality.isin([0, 0x40000000]).groupby(clocks.valid).all()
    pairs = pairs.loc[pairs.channels.eq(2) & good]
    pairs.index = pd.to_datetime(pairs.index, format="%Y%m%dT%H", utc=True).rename(
        "valid_time"
    )
    proxy = (
        predictions[["valid_time", "prediction"]]
        .merge(pairs[["available"]], on="valid_time", validate="one_to_one")
        .rename(columns={"prediction": "value"})
    )
    proxy["source"] = "reconstructed"
    real = pd.read_parquet(
        ISSUED,
        columns=[
            "target_time",
            "image_slot",
            "source_cutoff",
            "available_at",
            "native",
        ],
    ).rename(
        columns={
            "target_time": "valid_time",
            "available_at": "available",
            "native": "value",
        }
    )
    if (
        not (real.valid_time - real.image_slot).eq(96 * HOUR).all()
        or real.source_cutoff.gt(real.available).any()
    ):
        raise ValueError("Inconsistent clocks in archived PROSWIN releases")
    real["source"] = "issued"
    combined = pd.concat([proxy, real[proxy.columns]], ignore_index=True)
    if not combined.available.gt(combined.valid_time - 96 * HOUR).all():
        raise ValueError(
            "The +96h fallback requires strictly positive AIA processing time"
        )
    return combined.sort_values(["available", "valid_time"])


def native(frame: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    look = frame[["issue_time", "valid_time"]].merge(records, on="valid_time")
    ready = look.loc[look.available.le(look.issue_time)].drop_duplicates(
        ["valid_time", "issue_time"], keep="first"
    )
    result = frame[["issue_time", "valid_time"]].merge(
        ready, on=["issue_time", "valid_time"], how="left", validate="one_to_one"
    )
    if not result.valid_time.equals(frame.valid_time.reset_index(drop=True)):
        raise ValueError("Misaligned native slots")
    return result


def weight(y: np.ndarray, base: np.ndarray, direct: np.ndarray) -> float:
    shift = direct - base
    use = np.isfinite(y + shift) & (np.abs(shift) > 1e-10)
    r = (y[use] - base[use]) / shift[use]
    mass = np.abs(shift[use])
    order = np.argsort(r)
    if len(r) < 20:
        raise ValueError("Insufficient blend fit data")
    return float(
        np.clip(r[order][np.searchsorted(np.cumsum(mass[order]), mass.sum() / 2)], 0, 1)
    )


def speed_calibration(
    raw: pd.DataFrame, year: int, lead: int, release: dict | None, science: pd.Series
) -> tuple:
    if release is not None:
        w = release["blend_weights"][lead - 1]
        fallback = np.array(release["residuals"]["fallback"][lead - 1])
        use_native = np.array(release["residuals"]["blend"][lead - 1])
    else:
        cal = target_frame(raw.v, year - 1, lead)
        cal_base = plasma_dlinear.forecast(
            raw.v, year, pd.DatetimeIndex(cal.issue_time), lead
        )
        before = cal.valid_time + HOUR <= jan(year)
        q4 = before & (cal.issue_time >= pd.Timestamp(year - 1, 10, 1, tz="UTC"))
        r = cal.truth - cal_base
        fallback = np.sort(r[q4].dropna().to_numpy())
        w = 0.0
        use_native = fallback
        if year == 2025 and lead < 96:
            direct = science.reindex(cal.valid_time).to_numpy()
            # Exact fold-1 output, dated July 2024 or later, after upstream training ends.
            w = weight(cal.truth.to_numpy(), cal_base, direct) if lead < 48 else 0.5
            use_native = np.sort(
                (cal.truth - (1 - w) * cal_base - w * direct)[q4].dropna().to_numpy()
            )
    return w, fallback, use_native


def speed_point(
    raw: pd.DataFrame,
    year: int,
    lead: int,
    records: pd.DataFrame,
    release: dict | None,
    science: pd.Series,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return point predictions and the two empirical residual distributions for this lead."""
    f = target_frame(raw.v, year, lead)
    base = plasma_dlinear.forecast(raw.v, year, pd.DatetimeIndex(f.issue_time), lead)
    nt = native(f, records)
    active = nt.value.notna().to_numpy() & (year >= 2025) & (lead < 96)
    w, fallback, use_native = speed_calibration(raw, year, lead, release, science)
    f["q50"] = np.where(active, (1 - w) * base + w * nt.value, base)
    f["mode"] = np.where(active, nt.source.fillna("fallback"), "fallback")
    return f, fallback, use_native


def speed(raw: pd.DataFrame, year: int, records: pd.DataFrame) -> pd.DataFrame:
    release = joblib.load(SPEED_RELEASE) if year == 2026 else None
    science = scientific_wind()
    frames = []
    for lead in LEADS:
        f, fallback, use_native = speed_point(
            raw, year, lead, records, release, science
        )
        active = f["mode"].ne("fallback").to_numpy()
        for mask, samples in [(~active, fallback), (active, use_native)]:
            if not mask.any():
                continue
            if len(samples) < 20 or not np.all(np.diff(samples) >= 0):
                raise ValueError("Missing speed calibration")
            center = f.loc[mask, "q50"]
            f.loc[mask, "q10"] = np.maximum(
                center + min(float(np.quantile(samples, 0.1)), 0), 0
            )
            f.loc[mask, "q90"] = np.maximum(
                center + max(float(np.quantile(samples, 0.9)), 0), 0
            )
            for threshold in THRESHOLDS:
                f.loc[mask, f"p{threshold}"] = 1 - np.searchsorted(
                    samples, threshold - center, side="left"
                ) / len(samples)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def density(
    raw: pd.DataFrame,
    year: int,
    leads: tuple[int, ...] = LEADS,
    *,
    load_fit: bool = False,
) -> pd.DataFrame:
    if year == 2026:
        bundle = json.loads(DENSITY_RELEASE.read_text())
    elif load_fit:
        bundle = json.loads((STORE / f"density_{year}.json").read_text())
    else:
        density_recent.SELECTION_START = jan(year - 1)
        density_recent.CALIBRATION_START = pd.Timestamp(year - 1, 10, 1, tz="UTC")
        density_recent.CALIBRATION_END = jan(year)
        bundle = density_recent.fit(raw.n.loc[: jan(year) - HOUR])
        (STORE / f"density_{year}.json").write_text(json.dumps(bundle, indent=2))
    svc = RecentPlasmaDensityQuantileFS(bundle)
    h = raw.n.shift(1)
    last = h.ffill(limit=2)
    window = svc.window
    med = (
        h.rolling(window, min_periods=window // 2)
        .median()
        .fillna(h.rolling(24, min_periods=12).median())
        .fillna(last)
    )
    parts = []
    for lead in leads:
        f = target_frame(raw.n, year, lead)
        idx = f.issue_time
        center = svc.weights[lead - 1] * np.log(
            last.reindex(idx).to_numpy() + svc.eps
        ) + (1 - svc.weights[lead - 1]) * np.log(med.reindex(idx).to_numpy() + svc.eps)
        f[["q10", "q50", "q90"]] = np.maximum(
            np.exp(center[:, None] + svc.offsets[lead - 1]) - svc.eps, 0
        )
        f["mode"] = "recent_l1"
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def temp(
    raw: pd.DataFrame,
    year: int,
    leads: tuple[int, ...] = LEADS,
    *,
    save_heads: bool = True,
) -> pd.DataFrame:
    release = joblib.load(TEMP_RELEASE) if year == 2026 else None
    history = temperature.vector_history(raw)
    parts = []
    for lead in leads:
        f = target_frame(raw.t, year, lead)
        x = history.reindex(f.issue_time).reset_index(drop=True)
        for col in ["q10", "q50", "q90"]:
            f[col] = np.nan
        f["mode"] = "missing"
        # The independent temperature product requests normalized_hourly, with no PROSWIN queue/cache.
        # Inputs received by the deployed head are based on completed normalized UTC hours.
        for mode in ("t_history", "tnv_history"):
            cols = FEATURES[mode]
            available = history.t_speed.notna()
            if mode == "tnv_history":
                available &= history.n_speed.notna() & history.v_speed.notna()
            if release is not None:
                model = lgb.Booster(model_str=release["heads"][mode][lead - 1])
                lo, hi = release["interval_offsets"][mode][lead - 1]
            else:
                y = raw.t.shift(-lead)
                dates = history.index
                valid = available & y.notna()
                end = dates + (lead + 1) * HOUR
                # The release trains at 6-hourly target times and validates daily target slots.
                train = (
                    valid
                    & (dates >= jan(2011))
                    & (end <= jan(year - 1))
                    & ((dates.hour + lead) % 6 == 0)
                )
                daily = valid & ((dates.hour + lead) % 24 == 0)
                oct1 = pd.Timestamp(year - 1, 10, 1, tz="UTC")
                select = daily & (dates >= jan(year - 1)) & (end <= oct1)
                cal = daily & (dates >= oct1) & (end <= jan(year))
                estimator = lgb.LGBMRegressor(**(temperature.PARAMS | {"n_jobs": 2}))
                estimator.fit(
                    history.loc[train, cols],
                    y.loc[train],
                    eval_set=[(history.loc[select, cols], y.loc[select])],
                    callbacks=[lgb.early_stopping(20, verbose=False)],
                )
                model = estimator.booster_
                calibration = y.loc[cal] - np.maximum(
                    model.predict(history.loc[cal, cols], num_threads=2), 0
                )
                lo, hi = calibration.quantile([0.1, 0.9])
                if save_heads:
                    model.save_model(str(STORE / f"temp_{year}_{lead}_{mode}.txt"))
            eligible = available.reindex(f.issue_time).to_numpy()
            point = np.maximum(model.predict(x.loc[eligible, cols], num_threads=2), 0)
            f.loc[eligible, ["q10", "q50", "q90"]] = np.stack(
                [np.maximum(point + min(lo, 0), 0), point, point + max(hi, 0)], axis=1
            )
            f.loc[eligible, "mode"] = mode
        parts.append(f)
        print(year, "temperature", lead, flush=True)
    return pd.concat(parts, ignore_index=True)


def summarize(
    frame: pd.DataFrame, climate: pd.Series, year: int, name: str
) -> tuple[list, list]:
    scores, binary = [], []
    for h, scope in frame.groupby("lead_hours"):
        part = scope.dropna(subset=["truth", "q10", "q50", "q90"])
        if part.empty or not (part.q10.le(part.q50) & part.q50.le(part.q90)).all():
            raise ValueError(f"Bad forecast {name} {year}")
        e = part.q50 - part.truth
        p = part.dropna(subset=["persistence"])
        n = len(part)
        c = float(climate.median())
        row = dict(
            year=year,
            target=name,
            lead_hours=int(h),
            n=n,
            planned=len(scope),
            observations=int(scope.truth.notna().sum()),
            first_target=part.valid_time.min(),
            last_target=part.valid_time.max(),
            mae=e.abs().mean(),
            rmse=np.sqrt(e.pow(2).mean()),
            bias=e.mean(),
            persistence_n=len(p),
            skill_mae_persistence=1
            - p.q50.sub(p.truth).abs().mean() / p.persistence.sub(p.truth).abs().mean(),
            skill_mae_climatology=1 - e.abs().mean() / part.truth.sub(c).abs().mean(),
            coverage80=(part.q10.le(part.truth) & part.truth.le(part.q90)).mean(),
            width80=part.q90.sub(part.q10).mean(),
            miss_low=part.truth.lt(part.q10).mean(),
            miss_high=part.truth.gt(part.q90).mean(),
            interval_score80=(
                part.q90
                - part.q10
                + 10 * (part.q10 - part.truth).clip(lower=0)
                + 10 * (part.truth - part.q90).clip(lower=0)
            ).mean(),
            native_count=int(part["mode"].isin(["reconstructed", "issued"]).sum()),
            recorded_native_count=int(part["mode"].eq("issued").sum()),
        )
        for q, col in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
            diff = part.truth - part[col]
            row[f"pinball_{col}"] = np.maximum(q * diff, (q - 1) * diff).mean()
        blocks = (part.valid_time - jan(year)) // (7 * 24 * HOUR)
        row["mae_lo95"], row["mae_hi95"], row["week_blocks"] = interval(e.abs(), blocks)
        scores.append(row)
        if name != "v":
            continue
        for threshold in THRESHOLDS:
            y = part.truth.ge(threshold)
            pred = part[f"p{threshold}"]
            flags = pred.ge(0.5)
            brier = (pred - y.astype(float)).pow(2).mean()
            b_lo, b_hi, _ = interval((pred - y.astype(float)).pow(2), blocks)
            tp = int((flags & y).sum())
            fp = int((flags & ~y).sum())
            fn = int((~flags & y).sum())
            binary.append(
                dict(
                    year=year,
                    target=name,
                    lead_hours=int(h),
                    threshold=threshold,
                    n=n,
                    positive=int(y.sum()),
                    brier=brier,
                    brier_lo95=b_lo,
                    brier_hi95=b_hi,
                    brier_skill=1
                    - brier
                    / (float(climate.ge(threshold).mean()) - y.astype(float))
                    .pow(2)
                    .mean(),
                    roc_auc=roc_auc_score(y, pred) if y.nunique() == 2 else None,
                    average_precision=average_precision_score(y, pred)
                    if y.any()
                    else None,
                    hits=tp,
                    false_alarms=fp,
                    misses=fn,
                    recall=tp / (tp + fn) if tp + fn else None,
                    false_alarm_ratio=fp / (tp + fp) if tp + fp else None,
                    csi=tp / (tp + fp + fn) if tp + fp + fn else None,
                )
            )
    return scores, binary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", choices=["v", "n", "t"], nargs="+", default=list(FILL)
    )
    args = parser.parse_args()
    raw = observations()
    OUT.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    cache = archived_wind()
    for target in args.target:
        rows, events = [], []
        for year in (2024, 2025, 2026):
            if target == "v":
                frame = speed(raw, year, cache)
            elif target == "n":
                frame = density(raw, year)
            else:
                frame = temp(raw, year)
            frame.to_parquet(STORE / f"{target}_{year}.parquet", index=False)
            ordered = raw.loc[
                (raw.index >= jan(2011)) & (raw.index < jan(year - 1)), target
            ].dropna()
            scores, binary = summarize(frame, ordered, year, target)
            rows.extend(scores)
            events.extend(binary)
            print(year, target, len(frame), flush=True)
        pd.DataFrame(rows).to_csv(
            STORE / f"scores_{target}.csv", index=False, float_format="%.9g"
        )
        if events:
            pd.DataFrame(events).to_csv(
                OUT / "speed_thresholds.csv", index=False, float_format="%.9g"
            )

    paths = [STORE / f"scores_{target}.csv" for target in FILL]
    if all(p.is_file() for p in paths):
        pd.concat([pd.read_csv(p) for p in paths], ignore_index=True).to_csv(
            OUT / "scores.csv", index=False, float_format="%.9g"
        )


if __name__ == "__main__":
    main()
