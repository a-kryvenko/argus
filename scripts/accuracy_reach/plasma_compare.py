"""Pair rolling plasma forecasts with archived NOAA ENLIL on identical UTC issues and targets."""

import json

import numpy as np
import pandas as pd

from .plasma_data import HOUR, LEADS, OUT, ROOT, STORE, digest, interval

ENLIL = ROOT / "data/mnt/accuracy_reach/enlil/hourly.parquet"
CME = ROOT / "data/experiments/ambient-cme-speed-2026-11-26"
THRESHOLDS = (450, 500, 600)


def compare() -> None:
    forecasts = pd.read_parquet(ENLIL)
    keys = ["issue_time", "valid_time", "lead_hours"]
    if (
        forecasts.duplicated(keys).any()
        or (forecasts.ready_at > forecasts.issue_time).any()
        or (forecasts.created_at > forecasts.ready_at).any()
    ):
        raise ValueError("ENLIL issue-time selection failed")
    phase = pd.read_parquet(
        CME / "hourly_phases.parquet",
        columns=["valid_time", "phase", "icme_id", "background_eligible"],
    )
    fronts = pd.read_parquet(
        CME / "events_richardson_cane.parquet", columns=["icme_id", "start"]
    )
    phase = phase.merge(fronts, on="icme_id", how="left", validate="many_to_one")
    scores, events = [], []
    for year in (2024, 2025, 2026):
        for target in ("v", "n", "t"):
            args = pd.read_parquet(STORE / f"{target}_{year}.parquet")
            frame = args.merge(
                forecasts[keys + ["run", "ready_at", "created_at", target]],
                on=keys,
                validate="one_to_one",
            )
            frame = frame.dropna(subset=["truth", "q50", target]).merge(
                phase, on="valid_time", how="left", validate="many_to_one"
            )
            if (
                (frame.valid_time - frame.issue_time)
                .ne(pd.to_timedelta(frame.lead_hours, unit="h"))
                .any()
            ):
                raise ValueError("Forecast lead mismatch")
            arrival = (
                frame.valid_time.ge(frame.start.dt.ceil("h"))
                & (frame.valid_time + HOUR).le(frame.start + 6 * HOUR)
                & frame.issue_time.le(frame.start)
            )
            for lead in LEADS:
                eligible = frame.lead_hours.eq(lead)
                for regime, mask in [
                    ("all", eligible),
                    ("background", eligible & frame.background_eligible.eq(True)),
                    ("arrival", eligible & arrival),
                ]:
                    part = frame.loc[mask]
                    row = dict(
                        year=year,
                        target=target,
                        lead_hours=lead,
                        regime=regime,
                        n=len(part),
                        noaa_runs=part.run.nunique(),
                        noaa_run_age_h_median=(
                            (part.issue_time - part.created_at) / HOUR
                        ).median(),
                        noaa_run_age_h_p90=(
                            (part.issue_time - part.created_at) / HOUR
                        ).quantile(0.9),
                        first_target=part.valid_time.min(),
                        last_target=part.valid_time.max(),
                    )
                    if len(part):
                        argus = part.q50 - part.truth
                        noaa = part[target] - part.truth
                        delta = argus.abs() - noaa.abs()
                        blocks = (
                            part.valid_time - pd.Timestamp(year, 1, 1, tz="UTC")
                        ) // (7 * 24 * HOUR)
                        if regime == "arrival":
                            blocks = part.icme_id
                        lo, hi, nblocks = interval(delta, blocks)
                        row.update(
                            argus_mae=argus.abs().mean(),
                            noaa_mae=noaa.abs().mean(),
                            argus_rmse=np.sqrt(argus.pow(2).mean()),
                            noaa_rmse=np.sqrt(noaa.pow(2).mean()),
                            delta_mae=delta.mean(),
                            lo95=lo,
                            hi95=hi,
                            blocks=nblocks,
                        )
                        if target == "v":
                            for k in THRESHOLDS:
                                obs = part.truth.ge(k).astype(float)
                                a = part[f"p{k}"].sub(obs).pow(2)
                                b = part[target].ge(k).astype(float).sub(obs).pow(2)
                                dlo, dhi, _ = interval(a - b, blocks)
                                events.append(
                                    dict(
                                        year=year,
                                        lead_hours=lead,
                                        regime=regime,
                                        threshold=k,
                                        n=len(part),
                                        positives=int(obs.sum()),
                                        argus_brier=a.mean(),
                                        noaa_binary_brier=b.mean(),
                                        delta=(a - b).mean(),
                                        lo95=dlo,
                                        hi95=dhi,
                                    )
                                )
                    scores.append(row)
            cols = [
                *keys,
                "truth",
                "q10",
                "q50",
                "q90",
                "mode",
                "run",
                "ready_at",
                "created_at",
                target,
                "phase",
                "icme_id",
            ]
            frame[cols].to_parquet(
                STORE / f"paired_{target}_{year}.parquet", index=False
            )
    pd.DataFrame(scores).to_csv(OUT / "paired.csv", index=False, float_format="%.9g")
    pd.DataFrame(events).to_csv(
        OUT / "speed_thresholds_paired.csv", index=False, float_format="%.9g"
    )
    (OUT / "noaa_provenance.json").write_text(
        json.dumps(
            {
                "model": "NOAA/SWPC WSA-ENLIL near-Earth L1 numerical forecast; NOAA single-fluid temperature differs from proton T.",
                "noaa_source": "https://registry.opendata.aws/noaa-wsa-enlil/",
                "forecast_ready": "Later of predeclared ENLIL model creation plus publication proxy and S3 archive timestamp; see scripts/accuracy_reach/enlil.py.",
                "clock": "Exact common Argus issue and target, latest eligible run chosen for complete UTC hour. Argus uses revised OMNI solar-wind observations assumed ready upon hour close.",
                "regime": "all includes uncatalogued intervals. Background excludes catalogue sheath/ejecta and 24 hours after exit. Arrival counts complete hours in first 6h from disturbance with forecasts issued by disturbance.",
                "uncertainty": "Paired difference Argus minus NOAA. Calendar-week block resampling (arrival: entire independent catalogue event), 4000 replicates, no CI below 6 groups.",
                "files": {
                    str(p.relative_to(ROOT)): digest(p)
                    for p in (
                        ENLIL,
                        CME / "hourly_phases.parquet",
                        CME / "events_richardson_cane.parquet",
                    )
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    compare()
