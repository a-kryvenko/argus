"""Collect compact SWPC L1 forecasts and construct same-cutoff hourly forecasts."""

import argparse
import hashlib
import io
import json
import re
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/mnt/accuracy_reach/enlil"
BASE = "https://noaa-wsa-enlil-pds.s3.amazonaws.com/"
OLD = ROOT / "data/experiments/enlil_profiles_sources_v1"
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
LEADS = [1, 3, 6, 12, 24, 48, 72, 96]
CUT = pd.Timestamp("2026-12-05", tz="UTC")
SESSIONS = threading.local()


def session() -> requests.Session:
    if not hasattr(SESSIONS, "client"):
        SESSIONS.client = requests.Session()
        SESSIONS.client.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4,
                    backoff_factor=0.5,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
    return SESSIONS.client


def listing(prefix: str, delimiter: str = "") -> tuple[list[dict], list[str]]:
    items, folders = [], []
    params = {"list-type": "2", "prefix": prefix, "delimiter": delimiter}
    while True:
        response = session().get(BASE, params=params, timeout=45)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for obj in root.findall("s:Contents", NS):
            items.append(
                dict(
                    key=obj.findtext("s:Key", namespaces=NS),
                    size=int(obj.findtext("s:Size", namespaces=NS)),
                    modified=obj.findtext("s:LastModified", namespaces=NS),
                    etag=obj.findtext("s:ETag", namespaces=NS),
                )
            )
        folders.extend(
            folder.text for folder in root.findall("s:CommonPrefixes/s:Prefix", NS)
        )
        token = root.findtext("s:NextContinuationToken", namespaces=NS)
        if not token:
            return items, folders
        params["continuation-token"] = token


def collect() -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    (STORE / "raw").mkdir(exist_ok=True)
    old_manifest = OLD / "download.json"
    history = (
        json.loads(old_manifest.read_text()) if old_manifest.is_file() else {"runs": []}
    )
    cache = {r["key"]: r for r in history["runs"]}
    # The old inventory is historical. New or replaced objects are detected by the live listing.
    dirs, full_archives = [], []
    for period in ["202312", "2024", "2025", "2026"]:
        _, folders = listing("wsa_enlil." + period, "/")
        for folder in folders:
            if folder[10:18] > "20261205":
                continue
            if re.fullmatch(r"wsa_enlil\.\d{8}_\d+/", folder):
                dirs.append(folder)
            elif re.fullmatch(r"wsa_enlil\.\d{8}/", folder):
                full_archives.append(folder)

    def fetch(folder: str) -> list[dict]:
        _, models = listing(folder, "/")
        rows = []
        for model in models:
            if "/wsa_enlil_" not in model:
                continue
            key = model + "evo.l1.nc"
            objs, _ = listing(key)
            for obj in objs:
                if obj["key"] != key:
                    continue
                old = cache.get(key)
                if (
                    old
                    and (OLD / "raw" / old["file"]).is_file()
                    and old["size"] == obj["size"]
                    and pd.Timestamp(old["last_modified"])
                    == pd.Timestamp(obj["modified"])
                ):
                    path = OLD / "raw" / old["file"]
                    if (
                        not path.is_file()
                        or hashlib.sha256(path.read_bytes()).hexdigest()
                        != old["sha256"]
                    ):
                        raise ValueError(f"Bad pinned ENLIL file {key}")
                else:
                    path = (
                        STORE
                        / "raw"
                        / (
                            hashlib.sha256((key + obj["etag"]).encode()).hexdigest()
                            + ".nc"
                        )
                    )
                    if not path.exists():
                        reply = session().get(BASE + key, timeout=60)
                        reply.raise_for_status()
                        if (
                            len(reply.content) != obj["size"]
                            or reply.headers["ETag"] != obj["etag"]
                        ):
                            raise ValueError(f"Object changed during download {key}")
                        path.write_bytes(reply.content)
                rows.append(
                    dict(
                        **obj,
                        file=str(path.relative_to(ROOT)),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
        return rows

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [r for result in pool.map(fetch, sorted(set(dirs))) for r in result]
    (STORE / "compact_inventory.json").write_text(
        json.dumps(
            dict(runs=rows, directories=dirs, tar_directories=full_archives), indent=1
        )
    )


def profile(path: Path, sha: str) -> tuple[pd.Timestamp, pd.DataFrame]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Digest differs for {path}")
    engine = "scipy" if raw.startswith(b"CDF") else "h5netcdf"
    with xr.open_dataset(io.BytesIO(raw), engine=engine, decode_times=False) as ds:
        if ds.attrs["type"] != "EVO" or ds.attrs["label"] != "l1":
            raise ValueError(f"Unexpected station in {path}")
        for k, unit in {
            "TIME": "s",
            "D": "kg/m3",
            "T": "K",
            **dict.fromkeys(["V1", "V2", "V3"], "m/s"),
            **dict.fromkeys(["B1", "B2", "B3"], "T"),
        }.items():
            if ds[k].attrs["units"] != unit:
                raise ValueError(f"Unexpected unit for {k}")
        origin = pd.to_datetime(ds.attrs["rundate_cal"], utc=True)
        created = pd.to_datetime(ds.attrs["creation"], utc=True)
        time = (
            origin + pd.to_timedelta(ds.TIME.values.astype(float), unit="s")
        ).as_unit("ns")
        values = {
            "v": np.linalg.norm([ds[k].values for k in ("V1", "V2", "V3")], axis=0)
            / 1000.0,
            "n": ds.D.values.astype(float) / (1.67262192369e-27 * 1e6),
            "t": ds.T.values.astype(float),
            "bt": np.linalg.norm([ds[k].values for k in ("B1", "B2", "B3")], axis=0)
            * 1e9,
            **{k: ds[k].values.astype(float) * 1e9 for k in ("B1", "B2", "B3")},
        }
    if not time.is_monotonic_increasing or not time.is_unique:
        raise ValueError("Unordered timestamps")
    grid = pd.date_range(
        time[0].ceil("h"), time[-1].floor("h"), freq="min", inclusive="left"
    )
    x = time.asi8
    idx = np.clip(np.searchsorted(x, grid.asi8), 1, len(x) - 1)
    valid = (x[idx] - x[idx - 1]) <= pd.Timedelta(minutes=20).value
    minutes = pd.DataFrame(
        {
            k: np.where(valid, np.interp(grid.asi8, x, v), np.nan)
            for k, v in values.items()
        },
        index=grid,
    )
    hours = minutes.resample("h")
    averaged = hours.mean().where(hours.count().eq(60))
    components = ["B1", "B2", "B3"]
    averaged["bt_vector"] = np.linalg.norm(averaged[components].to_numpy(), axis=1)
    return created, averaged.drop(columns=components).dropna(how="all")


def build() -> None:
    inventory = json.loads((STORE / "compact_inventory.json").read_text())["runs"]
    extra = STORE / "tar_inventory_all.json"
    if extra.exists():
        inventory.extend(json.loads(extra.read_text())["runs"])
    parts = []
    for r in inventory:
        created, hourly = profile(ROOT / r["file"], r["sha256"])
        ready = max(
            (created + pd.Timedelta(hours=2)).ceil("h"), pd.Timestamp(r["modified"])
        )
        hourly = hourly.loc[(hourly.index >= ready) & (hourly.index < CUT)]
        parts.append(
            hourly.rename_axis("valid_time")
            .reset_index()
            .assign(run=r["key"], created_at=created, ready_at=ready)
        )
    all_hours = pd.concat(parts, ignore_index=True)
    all_hours.to_parquet(STORE / "runs_hourly.tmp.parquet", index=False)
    (STORE / "runs_hourly.tmp.parquet").replace(STORE / "runs_hourly.parquet")
    out = []
    for h in LEADS:
        p = all_hours.assign(
            issue_time=all_hours.valid_time - pd.Timedelta(hours=h), lead_hours=h
        )
        p = p.loc[p.ready_at.le(p.issue_time) & p.valid_time.ge("2024-01-01")]
        out.append(
            p.sort_values(["valid_time", "created_at", "run"]).drop_duplicates(
                "valid_time", keep="last"
            )
        )
    pairs = pd.concat(out, ignore_index=True)
    if (
        pairs.duplicated(["valid_time", "lead_hours"]).any()
        or (pairs.ready_at > pairs.issue_time).any()
    ):
        raise AssertionError("Invalid ENLIL time join")
    pairs.to_parquet(STORE / "hourly.tmp.parquet", index=False)
    (STORE / "hourly.tmp.parquet").replace(STORE / "hourly.parquet")
    print(
        pairs.groupby([pairs.valid_time.dt.year, "lead_hours"])
        .size()
        .unstack()
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "build"])
    args = parser.parse_args()
    {"collect": collect, "build": build}[args.stage]()
