"""Evaluate fixed-coefficient JB2008 on accelerometer density along the GRACE-FO orbit."""

import argparse
import json
import numpy as np
import pandas as pd
from solar_common import ROOT, WORK, STORE, OUT, HOURS, paired_interval
from solar_wam_download import observations
from notebooks.workflows.training.thermosphere.models import jb_geometry, jb_evaluate
from forecast_core.models.jb2008_drivers import prepare_snapshot, DriverDataUnavailable


def measurements(year: int) -> pd.DataFrame:
    parts = []
    start = pd.Timestamp(f"{year - 1}-09-01", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    archives = []
    for y in (year - 1, year):
        if y == 2026:
            # NASA OMNI2 one-based words 41, 50 and 51 are Dst, ap and F10.7.
            raw = pd.read_csv(
                ROOT / "data/mnt/accuracy_reach/plasma/omni2_2026.dat.gz",
                sep=r"\s+",
                header=None,
                usecols=[0, 1, 2, 40, 49, 50],
            )
            clock = pd.to_datetime(
                raw[0].astype(str) + raw[1].astype(str).str.zfill(3),
                format="%Y%j",
                utc=True,
            ) + pd.to_timedelta(raw[2], unit="h")
            archives.append(
                pd.DataFrame(
                    dict(issue_time=clock, ap=raw[49], dst=raw[40], f10_7=raw[50])
                )
            )
        else:
            archives.append(
                pd.read_parquet(
                    ROOT / f"data/clean/omni_hourly/omni_{y}.parquet",
                    columns=["issue_time", "ap", "dst", "f10_7"],
                )
            )
    om = (
        pd.concat(archives, ignore_index=True)
        .set_index("issue_time")
        .sort_index()
        .loc[start:end]
    )
    for key, freq, stamp, release, limits in [
        ("f10_7", "D", 12, 24, (30, 500)),
        ("ap", "3h", 0, 3, (0, 400)),
        ("dst", "h", 0, 1, (-2000, 100)),
    ]:
        data = om[key].where(om[key].between(*limits)).resample(freq)
        if data.nunique().gt(1).any():
            raise ValueError(f"Inconsistent values in closed {key} bin")
        values = data.first().dropna()
        parts.append(
            pd.DataFrame(
                dict(
                    metric=key,
                    value=values.to_numpy(),
                    observed_at=values.index + pd.Timedelta(hours=stamp),
                    available_at=values.index + pd.Timedelta(hours=release),
                )
            )
        )
    daily = (
        pd.read_parquet(WORK / f"index_inputs_{year}.parquet")
        .sort_index()
        .loc[start:end]
    )
    for key in ("s10", "m10", "y10"):
        data = daily[key].where(daily[key] > 0).dropna()
        parts.append(
            pd.DataFrame(
                dict(
                    metric=key,
                    value=data.to_numpy(),
                    observed_at=data.index + pd.Timedelta(hours=12),
                    available_at=data.index + pd.Timedelta(days=1),
                )
            )
        )
    return pd.concat(parts, ignore_index=True).sort_values("observed_at")


def published_background(year: int) -> pd.DataFrame:
    # Clio timestamps each SET centered index on the last day of the covered
    # 81-day window. Public availability is later still. Both guards are needed.
    raw = pd.read_csv(STORE / "SOLFSMY.TXT", sep=r"\s+", header=None, comment="#")
    day = pd.to_datetime(
        raw[0].astype(str) + raw[1].astype(str).str.zfill(3), format="%Y%j", utc=True
    )
    frames = []
    for key, col in [
        ("f10_7_81mean", 4),
        ("s10_81mean", 6),
        ("m10_81mean", 8),
        ("y10_81mean", 10),
    ]:
        frames.append(
            pd.DataFrame(
                dict(
                    metric=key,
                    value=raw[col],
                    observed_at=day + pd.Timedelta(days=40, hours=12),
                    available_at=day + pd.Timedelta(days=46),
                )
            )
        )
    solar = pd.read_csv(
        STORE / "SW-All.csv", usecols=["DATE", "F10.7_DATA_TYPE", "F10.7_OBS_LAST81"]
    )
    solar = solar.loc[solar["F10.7_DATA_TYPE"].eq("OBS")]
    day = pd.to_datetime(solar.DATE, utc=True)
    frames.append(
        pd.DataFrame(
            dict(
                metric="f10_7_81mean",
                value=solar["F10.7_OBS_LAST81"],
                observed_at=day + pd.Timedelta(hours=20),
                available_at=day + pd.Timedelta(days=1),
            )
        )
    )
    means = pd.concat(frames, ignore_index=True)
    begin = pd.Timestamp(f"{year - 1}-09-01", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    return means.loc[
        means.observed_at.between(begin, end)
        & means.value.gt(0)
        & np.isfinite(means.value)
    ].copy()


def density_forecasts(
    obs: pd.DataFrame, leads: tuple[int, ...] = HOURS
) -> pd.DataFrame:
    geom = jb_geometry(obs)
    results = []
    for y in sorted(obs.target_time.dt.year.unique()):
        inputs = pd.concat(
            [measurements(y), published_background(y)], ignore_index=True
        )
        cache = {}
        for i, row in enumerate(obs.itertuples(index=False)):
            if row.target_time.year != y:
                continue
            for h in leads:
                issue = row.target_time - pd.Timedelta(hours=h)
                if issue.year != y:
                    continue
                if issue not in cache:
                    available = inputs.loc[
                        inputs.available_at.le(issue)
                        & inputs.observed_at.between(
                            issue - pd.Timedelta(days=90), issue
                        )
                    ]
                    try:
                        cache[issue] = (prepare_snapshot(available, issue).values, "")
                    except DriverDataUnavailable as exc:
                        cache[issue] = (None, str(exc))
                state, error = cache[issue]
                results.append(
                    dict(
                        year=y,
                        target_time=row.target_time,
                        issue_time=issue,
                        valid_time=row.valid_time,
                        lead_hours=h,
                        altitude_km=row.altitude_km,
                        latitude_deg=row.latitude_deg,
                        longitude_deg=row.longitude_deg,
                        truth=row.truth,
                        jb2008=jb_evaluate(geom[i], state) if state else np.nan,
                        error=error,
                    )
                )
        print(y, len(cache), "driver snapshots", flush=True)
    return pd.DataFrame(results)


def evaluate() -> None:
    data = density_forecasts(observations())
    data.to_parquet(WORK / "density_predictions.parquet", index=False)
    listed = [
        pd.Timestamp(r["date"], tz="UTC")
        for r in json.loads((STORE / "gracefo/sources.json").read_text())
        if "sha256" in r
    ]
    scheduled = pd.DatetimeIndex(
        [day + pd.Timedelta(hours=hour) for day in listed for hour in (0, 6, 12, 18)]
    )
    rows = []
    for (y, h), group in data.groupby(["year", "lead_hours"]):
        valid = group.dropna(subset=["jb2008"])
        err = valid.jb2008 - valid.truth
        ratio = valid.jb2008 / valid.truth
        rows.append(
            dict(
                year=y,
                lead_hours=h,
                scope="orbital driver-persistence extrapolation"
                if h > 48
                else "orbital point diagnostic",
                requested=int(
                    (
                        (scheduled.year == y)
                        & ((scheduled - pd.Timedelta(hours=h)).year == y)
                    ).sum()
                ),
                quality_truth=len(group),
                n=len(valid),
                days=valid.target_time.dt.date.nunique(),
                first_valid=valid.valid_time.min(),
                last_valid=valid.valid_time.max(),
                min_altitude_km=valid.altitude_km.min(),
                max_altitude_km=valid.altitude_km.max(),
                mae=err.abs().mean(),
                rmse=np.sqrt((err**2).mean()),
                bias=err.mean(),
                mape_pct=100 * (ratio - 1).abs().mean(),
                log_rmse=np.sqrt((np.log(ratio) ** 2).mean()),
            )
        )
    pd.DataFrame(rows).to_csv(
        OUT / "density_scores.csv", index=False, float_format="%.7g"
    )
    data.loc[data.jb2008.isna()].groupby(["year", "error"]).size().rename(
        "rows"
    ).to_csv(OUT / "density_gaps.csv")


def compare() -> None:
    wam = pd.read_parquet(STORE / "wam_orbit/scores_input.parquet")
    argus = pd.read_parquet(WORK / "density_predictions.parquet")
    pairs = argus.merge(
        wam[
            [
                "target_time",
                "issue_time",
                "model",
                "cycle",
                "published",
                "sample_sha256",
            ]
        ],
        on=["target_time", "issue_time"],
        how="left",
        validate="one_to_one",
    )
    pairs.to_parquet(WORK / "density_paired.parquet", index=False)
    rows = []
    for (y, h), group in pairs.groupby(["year", "lead_hours"]):
        p = group.dropna(subset=["model", "jb2008"]).copy()
        assert (
            (p.published <= p.issue_time).all()
            and (p.cycle <= p.published).all()
            and (p.target_time - p.cycle <= pd.Timedelta(hours=48)).all()
        )
        e1 = (p.jb2008 - p.truth).abs()
        e2 = (p.model - p.truth).abs()
        days = p.target_time.dt.date.nunique()
        low, high = paired_interval(p.target_time, e1 - e2)
        rows.append(
            dict(
                year=y,
                lead_hours=h,
                n=len(p),
                wam_available=group.model.notna().sum(),
                days=days,
                wam_native_lead_median_h=(p.target_time - p.cycle)
                .dt.total_seconds()
                .median()
                / 3600,
                wam_native_lead_p90_h=(p.target_time - p.cycle)
                .dt.total_seconds()
                .quantile(0.9)
                / 3600,
                first_valid=p.valid_time.min(),
                last_valid=p.valid_time.max(),
                argus_mae=e1.mean(),
                noaa_mae=e2.mean(),
                delta_argus_minus_noaa=(e1 - e2).mean(),
                ci95_low=low,
                ci95_high=high,
                argus_mape_pct=100 * (e1 / p.truth).mean(),
                noaa_mape_pct=100 * (e2 / p.truth).mean(),
            )
        )
    pd.DataFrame(rows).to_csv(
        OUT / "density_paired.csv", index=False, float_format="%.7g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["evaluate", "compare"])
    args = parser.parse_args()
    (evaluate if args.stage == "evaluate" else compare)()
