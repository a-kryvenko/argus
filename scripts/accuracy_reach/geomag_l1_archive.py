"""Extend the SWPC minute archive and the same blind detector through December 4."""

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import pandas as pd

from notebooks.lib.artifacts.integrity import digest, write_json
from notebooks.workflows.revalidation import cme_l1_kp_training_archive as archive
from notebooks.workflows.revalidation import cme_l1_update_inputs as blind
from notebooks.workflows.revalidation.cme_onset_native import read_minutes, request_url

from .geomag_ordinal import ROOT

DIRECTORY = ROOT / "data/mnt/accuracy_reach/geomag/l1_2026"
RAW = DIRECTORY / "native_raw"
START = pd.Timestamp("2026-01-01", tz="UTC")
END = pd.Timestamp("2026-12-05", tz="UTC")
DAYS = [
    "2025-12-30",
    *pd.date_range(START, END, freq="MS").strftime("%Y-%m-%d"),
    "2026-12-05",
]


def collect(item: tuple[str, str, str]) -> None:
    kind, start, end = item
    dest = RAW / f"{kind}-{start}.csv"
    if dest.exists():
        return
    cached = blind.NATIVE / "native_raw" / dest.name
    if cached.is_file():
        raw = cached.read_bytes()
    else:
        url = request_url(kind, start, end)
        for attempt in range(3):
            try:
                with urlopen(url, timeout=100) as response:
                    raw = response.read()
                if not raw.startswith(b"time_tag,"):
                    raise ValueError(f"Unexpected HAPI data in {url}: {raw[:100]}")
                break
            except OSError:
                if attempt == 2:
                    raise
    temporary = dest.with_suffix(".tmp")
    temporary.write_bytes(raw)
    read_minutes(temporary, kind, start, end)
    temporary.replace(dest)


def load_streams() -> tuple[dict, pd.DataFrame, pd.Timestamp, pd.Timestamp, dict]:
    receipt = json.loads((DIRECTORY / "manifest.json").read_text())
    for key in (
        "mag_minutes.parquet",
        "plasma_minutes.parquet",
        "l1_trigger_log.parquet",
    ):
        if digest(DIRECTORY / key) != receipt["output_sha256"][key]:
            raise ValueError(f"Archive changed: {key}")
    streams = {
        kind: pd.read_parquet(DIRECTORY / f"{kind}_minutes.parquet")
        for kind in ("mag", "plasma")
    }
    return (
        streams,
        pd.read_parquet(DIRECTORY / "l1_trigger_log.parquet"),
        START,
        END,
        receipt,
    )


def run() -> None:
    RAW.mkdir(exist_ok=True, parents=True)
    tasks = [
        (kind, start, end)
        for kind in ("mag", "plasma")
        for start, end in itertools.pairwise(DAYS)
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(collect, tasks))
    streams, sources = archive.load_sources(RAW, DAYS)
    for kind, frame in streams.items():
        frame.to_parquet(DIRECTORY / f"{kind}_minutes.parquet")
    clock = pd.date_range(
        pd.Timestamp(DAYS[0], tz="UTC"),
        END,
        freq="min",
        inclusive="left",
        name="l1_time",
    )
    wind = pd.concat(streams.values(), axis=1, verify_integrity=True).reindex(clock)[
        blind.WIND
    ]
    triggers, eligible = blind.detect(wind, start=START, end=END)
    training_triggers = pd.read_parquet(blind.OUTPUT / "l1_trigger_log.parquet")
    first_half = triggers[triggers.trigger_time.lt("2026-07-01")].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        first_half, training_triggers[first_half.columns], check_dtype=False
    )
    wind["travel_minutes"] = blind.travel_time(
        wind.v.rolling(5, min_periods=3).median()
    )
    wind = wind.dropna().reset_index()
    wind["earth_time"] = wind.l1_time + wind.travel_minutes * blind.MINUTE
    results = {
        "l1_wind_minutes.parquet": wind,
        "l1_trigger_log.parquet": triggers,
        "native_hourly.parquet": archive.hourly(streams, clock.min(), END),
    }
    for name, result in results.items():
        result.to_parquet(DIRECTORY / name, index=False)
    files = [*results, "mag_minutes.parquet", "plasma_minutes.parquet"]
    write_json(
        DIRECTORY / "manifest.json",
        {
            "sources": sources,
            "start": str(START),
            "end": str(END),
            "h1_trigger_parity": len(first_half),
            "n_triggers": len(triggers),
            "eligible_minutes": int(eligible.sum()),
            "output_sha256": {k: digest(DIRECTORY / k) for k in files},
            "detector_sha256": digest(blind.__file__),
        },
    )
    print(len(triggers), "triggers; first half parity", len(first_half), flush=True)


if __name__ == "__main__":
    run()
