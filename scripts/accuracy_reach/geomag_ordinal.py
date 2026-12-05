"""Refit the frozen Kp/ap ordinal recipe for an expanding historical origin."""

import argparse
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import lightgbm as lgb
import numpy as np
import pandas as pd

from notebooks.lib.artifacts.integrity import digest
from notebooks.workflows.revalidation.cme_onset_geomag import read_gfz
from notebooks.workflows.revalidation.tabular import source_frame

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/experiments/accuracy_reach/geomag"
REPORT = ROOT / "docs/accuracy/reach/geomag"
FROZEN = ROOT / "data/revalidation/frozen/2026-11-26-kp-ap-v1/ordinal"
GFZ = ROOT / "data/mnt/accuracy_reach/geomag/gfz_kp_ap.txt"
LEADS = (1, 3, 6, 12, 24, 48, 72, 96)


def bounds(year: int, role: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    january = pd.Timestamp(f"{year}-01-01", tz="UTC")
    previous = january - pd.DateOffset(years=1)
    october = previous + pd.DateOffset(months=9)
    parts = {
        "train": (pd.Timestamp("2011-01-01", tz="UTC"), previous),
        "selection": (previous, october),
        "calibration": (october, january),
        "test": (
            january,
            min(january + pd.DateOffset(years=1), pd.Timestamp("2026-12-05", tz="UTC")),
        ),
    }
    return parts[role]


def recipe(year: int) -> ModuleType:
    path = FROZEN / "argus-ordinal-kpap.py"
    spec = importlib.util.spec_from_file_location("reach_ordinal_recipe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.bounds = lambda role: bounds(year, role)
    module.source_frame = lambda _: source_frame(year - 1)
    module.DIR = STORE / f"ordinal_fit_{year}" if year < 2026 else FROZEN
    return module


def check_development_sources(info: dict, year: int) -> None:
    for key, expected in info["development_sources"].items():
        path = ROOT / "data/clean/omni_hourly" / Path(key).name
        if (
            int(path.stem.removeprefix("omni_")) >= year
            or not path.is_file()
            or digest(path) != expected
        ):
            raise ValueError(f"Unverified pre-test development source {path}")


def forecast(year: int, leads: tuple[int, ...]) -> pd.DataFrame:
    mod = recipe(year)
    STORE.mkdir(exist_ok=True, parents=True)
    if year < 2026 and not (mod.DIR / "freeze.json").exists():
        destination = mod.DIR
        with TemporaryDirectory(dir=STORE) as temporary:
            mod.DIR = Path(temporary) / "ordinal"
            mod.fit()
            destination.mkdir(exist_ok=True)
            for name in ("model.txt", "freeze.json"):
                (mod.DIR / name).replace(destination / name)
        mod.DIR = destination
    info = json.loads((mod.DIR / "freeze.json").read_text())
    check_development_sources(info, year)
    if mod.digest(mod.DIR / "model.txt") != info["model_sha256"]:
        raise RuntimeError("Unverified ordinal weights")
    if year == 2026:
        serving = json.loads(
            (ROOT / "configs/models/geomagnetic-ordinal-v1.json").read_text()
        )
        if any(
            serving[k] != info[k]
            for k in ("model_sha256", "features", "calibration", "calibration_bands")
        ):
            raise ValueError("Ordinal replay differs from registered parameters")
    from .geomag_hourly import test_archive

    raw, prior = test_archive(year)
    features, recurrence, _ = mod.indexed_features(raw, prior)
    start, end = bounds(year, "test")
    truth = read_gfz(GFZ, start, end)
    frame = mod.pairs(truth.kp, "test", [h for h in leads if h <= 48], 3)
    # Mirror the serving adapter: at least one Kp in the trailing 168-hour window.
    available = prior.kp.notna().rolling(168, min_periods=1).max().eq(1)
    frame = frame.loc[
        available.reindex(frame.issue_time, fill_value=False).to_numpy()
    ].copy()
    frame = frame.drop(columns="kp").join(
        truth[["kp", "ap", "kp_definitive"]], on="valid_time"
    )
    frame = frame[frame.kp.between(0, 9) & frame.ap.between(0, 400)].reset_index(
        drop=True
    )
    # Map the published GFZ decimal representation to the underlying Kp thirds.
    if np.abs(frame.kp * 3 - np.rint(frame.kp * 3)).max() > 0.011:
        raise ValueError("Non-ordinal GFZ Kp")
    frame["kp"] = np.rint(frame.kp * 3) / 3
    model = lgb.Booster(model_file=str(mod.DIR / "model.txt"))
    x = mod.assemble(frame, features, recurrence)
    proba = mod.apply_calibration(frame, mod.predict(model, x), info["calibration"])
    for k in (4, 5, 6):
        frame[f"p{k}"] = proba[:, k * 3 - 1]
    frame["median"] = (proba > 0.5).sum(axis=1) / 3.0
    frame[["q10", "q50", "q90"]] = mod.quantiles(proba)
    frame["persist_kp"] = prior.kp.reindex(frame.issue_time).to_numpy()
    frame["persist_ap"] = prior.ap.reindex(frame.issue_time).to_numpy()
    return frame


def run(year: int) -> None:
    frame = forecast(year, LEADS)
    frame.to_parquet(STORE / f"ordinal_{year}.parquet", index=False)
    print(year, frame.groupby("lead_hours").size().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="+")
    for test_year in parser.parse_args().years:
        run(test_year)
