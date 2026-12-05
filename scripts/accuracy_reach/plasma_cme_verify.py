"""Check multi-lead CME increments against Prophet's frozen runtime at 2026 event issues."""

import json

import joblib
import numpy as np
import pandas as pd
from common.schemas.observation import Observation
from forecast.inputs import ForecastInputs
from forecast_core.solar_events.speed_model import speed_outlook

from notebooks.workflows.revalidation.ambient_speed_events import publication_snapshot

from .plasma import archived_wind
from .plasma_cme import DATASET, RELEASE, full_background, publications, vintage
from .plasma_data import HOUR, LEADS, OUT, STORE, observations


def verify() -> None:
    raw = observations()
    native = (
        archived_wind()
        .drop_duplicates("valid_time", keep="first")
        .set_index("valid_time")
    )
    published, _ = publications()
    for r in published:
        co, submitted, version = r["run_order"]
        r.update(
            simulation_id=f"{r['event_id']}@{co.isoformat()}:{submitted.isoformat()}:{version:08d}:{r['available'].isoformat()}",
            notification="verified_archive",
            sha256="verified_by_publications",
        )
    bundle = joblib.load(RELEASE)
    reconstructed, fit_report = vintage(2026, audit_refit=True)
    x = pd.read_parquet(DATASET, columns=reconstructed["features"]).astype("float32")
    frozen_peak = bundle["fallback"]["peak"]
    rebuilt_peak = reconstructed["peak"]
    np.testing.assert_allclose(
        frozen_peak["model"].predict(x),
        rebuilt_peak["model"].predict(x),
        rtol=0,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        frozen_peak["offsets"], rebuilt_peak["offsets"], rtol=0, atol=0.001
    )
    np.testing.assert_allclose(
        bundle["timing_offsets_hours"], reconstructed["timing_offsets_hours"]
    )
    frames = pd.read_parquet(STORE / "cme_2026.parquet")
    f = frames.loc[frames.lead_hours.eq(24) & frames.increment.gt(1)].sort_values(
        "issue_time"
    )
    dates = pd.DatetimeIndex(
        f.iloc[np.linspace(0, len(f) - 1, 12, dtype=int)].issue_time
    )
    base = full_background(2026, raw, dates, native)
    checks = []
    for i, issue in enumerate(dates):
        events, _, status = publication_snapshot(published, issue)
        wind = raw.loc[
            (raw.index + HOUR <= issue) & (raw.index + HOUR >= issue - 26 * HOUR)
        ]
        obs = {
            f"{name}_observations": [
                {"issue_time": t, k: val} for t, val in wind[k].dropna().items()
            ]
            for name, k in [("speed", "v"), ("density", "n")]
        }
        known = native.loc[
            (native.available <= issue)
            & (native.index >= issue - 7 * 24 * HOUR)
            & (native.index <= issue + 96 * HOUR)
        ]
        inp = ForecastInputs(
            as_of=issue,
            read_at=issue,
            observations=Observation(points=[]),
            proswin_predictions=[
                {
                    "valid_time": t,
                    "image_slot": t - 96 * HOUR,
                    "available_at": r.available,
                    "value": r.value,
                }
                for t, r in known.iterrows()
            ],
            **obs,
        )
        clock = pd.date_range(issue + HOUR, periods=96, freq="h")
        result = speed_outlook(
            inp,
            events,
            bundle,
            clock,
            base[i],
            integration_version="cme-arrival-arc-v3",
        )
        j = np.asarray(LEADS) - 1
        actual = np.array([p["speed_integrated"] for p in result["points"]])[j]
        replay = (
            frames.loc[frames.issue_time.eq(issue)]
            .set_index("lead_hours")
            .loc[list(LEADS), "corrected"]
            .to_numpy()
        )
        np.testing.assert_allclose(actual, replay, rtol=0, atol=0.0002)
        checks.append(
            dict(
                issue=str(issue),
                leads=len(j),
                runs=len(events),
                state=status,
                max_abs_error=float(np.abs(actual - replay).max()),
            )
        )
    (OUT / "cme_parity.json").write_text(
        json.dumps(
            {"runtime": checks, "refit_2026_register_parity": fit_report}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    verify()
