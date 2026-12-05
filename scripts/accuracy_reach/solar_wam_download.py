"""Extract audited orbital samples from operational NOAA fixed-height forecast objects."""

from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import threading
import requests
import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter
from solar_common import STORE, ROOT, WORK
import sys

sys.path.insert(0, str(ROOT / "notebooks/workflows/training/thermosphere"))
from run import load_observations

BASE = "https://noaa-nws-wam-ipe-pds.s3.amazonaws.com/v1.2"
LEADS = (1, 3, 6, 12, 24, 48)
LOCAL = threading.local()


def observations() -> pd.DataFrame:
    manifest = (STORE / "gracefo/sources.json").read_bytes()
    cache = WORK / ("orbital_points_" + sha256(manifest).hexdigest() + ".parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    dates = [r["date"] for r in json.loads(manifest) if "sha256" in r]
    data, _ = load_observations([[d, d] for d in dates], STORE / "gracefo")
    rows = data[
        data.target_time.dt.hour.mod(6).eq(0) & data.target_time.dt.minute.eq(0)
    ].reset_index(drop=True)
    with tempfile.NamedTemporaryFile(dir=WORK, suffix=".parquet", delete=False) as io:
        temporary = Path(io.name)
    rows.to_parquet(temporary, index=False)
    temporary.replace(cache)
    return rows


def match_observation(row: tuple, dest: Path, leads: tuple[int, ...] = LEADS) -> list:
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3,
                    backoff_factor=0.25,
                    status_forcelist=(429, 500, 502, 503, 504),
                )
            ),
        )
    session = LOCAL.session
    target = row.target_time
    alt, lat, lon = row.altitude_km, row.latitude_deg, row.longitude_deg % 360
    cache = {}

    def fetch(cycle: pd.Timestamp, deadline: pd.Timestamp) -> dict:
        url = f"{BASE}/wfs.{cycle:%Y%m%d}/{cycle:%H}/wam_fixed_height.wfs.t{cycle:%H}z.wam10.{target:%Y%m%d_%H%M%S}.nc"
        key = f"{cycle:%Y%m%d%H}_{target:%Y%m%d%H}"
        path = dest / f"{key}.npz"

        def request(first: int, last: int):
            resp = session.get(
                url, headers={"Range": f"bytes={first}-{last}"}, timeout=(7, 20)
            )
            resp.raise_for_status()
            if resp.status_code != 206 or len(resp.content) != last - first + 1:
                raise ValueError(
                    f"Unexpected HTTP range {resp.status_code} {len(resp.content)}"
                )
            return resp

        try:
            if path.exists():
                with np.load(path) as fields:
                    header, slab, first, size, published = (
                        fields["header"].tobytes(),
                        fields["slab"].tobytes(),
                        int(fields["offset"]),
                        int(fields["size"]),
                        pd.Timestamp(str(fields["published"])),
                    )
            else:
                h = request(0, 4095)
                published = pd.Timestamp(
                    parsedate_to_datetime(h.headers["Last-Modified"])
                ).tz_convert("UTC")
                if published > deadline:
                    return dict(cycle=cycle, published=published, url=url)
                header = h.content
                size = int(h.headers["Content-Range"].split("/")[-1])
                slab = None
            # Reconstruct a sparse temporary classic NetCDF container; only coordinates,
            # header and the two bracketing altitude planes are required for interpolation.
            with tempfile.TemporaryFile() as tmp:
                tmp.truncate(size)
                tmp.seek(0)
                tmp.write(header)
                tmp.flush()
                tmp.seek(0)
                with netcdf_file(tmp, mode="r", mmap=True) as f:
                    den = f.variables["den"]
                    z = f.variables["hlevs"].data.copy()
                    ys = f.variables["lat"].data.copy()
                    xs = f.variables["lon"].data.copy()
                    valid = pd.Timestamp("1970-01-01", tz="UTC") + pd.to_timedelta(
                        float(f.variables["time"].data[0]), unit="D"
                    )
                    if (
                        den.dimensions != ("time", "hlevs", "lat", "lon")
                        or den.units != b"kg m^-3"
                        or abs((valid - target).total_seconds()) > 0.01
                    ):
                        raise ValueError(
                            "Forecast grid, unit or verification time mismatch"
                        )
                    iz = np.searchsorted(z, alt, side="right") - 1
                    if not 0 <= iz < len(z) - 1:
                        raise ValueError("Altitude outside grid")
                    stride = den.data.strides[1]
                    offset = (
                        den.data.__array_interface__["data"][0]
                        - f._mm_buf.__array_interface__["data"][0]
                        + int(iz) * stride
                    )
                    del den
                if slab is None:
                    response = request(offset, offset + 2 * stride - 1)
                    slab = response.content
                    first = offset
                    np.savez_compressed(
                        path,
                        header=np.frombuffer(header, "u1"),
                        slab=np.frombuffer(slab, "u1"),
                        offset=offset,
                        size=size,
                        published=published.isoformat(),
                    )
                if first != offset or len(slab) != 2 * stride:
                    raise ValueError("Downloaded slab offset mismatch")
                data = np.frombuffer(slab, dtype=">f4").reshape(2, len(ys), len(xs))
                ix = int(np.searchsorted(xs, lon, side="right") - 1) % len(xs)
                iy = int(
                    np.clip(np.searchsorted(ys, lat, side="right") - 1, 0, len(ys) - 2)
                )
                fx = ((lon - xs[ix]) % 360) / ((xs[(ix + 1) % len(xs)] - xs[ix]) % 360)
                fy = (lat - ys[iy]) / (ys[iy + 1] - ys[iy])
                fz = (alt - z[iz]) / (z[iz + 1] - z[iz])
                values = []
                for level in data:
                    terms = level[np.ix_([iy, iy + 1], [ix, (ix + 1) % len(xs)])]
                    if not np.all(
                        np.isfinite(terms) & (terms > 1e-16) & (terms < 1e-8)
                    ):
                        raise ValueError("Invalid density at a bracketing grid point")
                    values.append(
                        float(np.array([1 - fy, fy]) @ terms @ np.array([1 - fx, fx]))
                    )
                density = (1 - fz) * values[0] + fz * values[1]
            return dict(
                cycle=cycle,
                published=published,
                url=url,
                model=float(density),
                sample_sha256=sha256(header + slab).hexdigest(),
            )
        except (requests.RequestException, ValueError, TypeError, OSError) as exc:
            return dict(cycle=cycle, url=url, error=str(exc))

    output = []
    for lead in leads:
        issue = target - pd.Timedelta(hours=lead)
        if issue.year != target.year:
            continue
        cycle = issue.floor("6h")
        attempts = []
        while target - cycle <= pd.Timedelta(hours=48):
            if cycle not in cache:
                cache[cycle] = fetch(cycle, issue)
            item = cache[cycle]
            if "model" in item and item["published"] <= issue:
                break
            attempts.append(
                f"{cycle.isoformat()} {item.get('error', str(item.get('published')))}"
            )
            cycle -= pd.Timedelta(hours=6)
        else:
            item = {}
        output.append(
            dict(
                valid_time=row.valid_time,
                target_time=target,
                issue_time=issue,
                lead_hours=lead,
                truth=row.truth,
                altitude_km=alt,
                **item,
                skipped=" | ".join(attempts),
            )
        )
    return output


def run(hourly: bool = False) -> None:
    dest = STORE / "wam_orbit"
    dest.mkdir(exist_ok=True)
    rows = observations()
    rows = rows.sort_values("target_time", ascending=False)
    leads = tuple(range(1, 49)) if hourly else LEADS
    with ThreadPoolExecutor(max_workers=16) as pool:
        matched = []
        for i, group in enumerate(
            pool.map(
                lambda row: match_observation(row, dest, leads),
                rows.itertuples(index=False),
            )
        ):
            matched.extend(group)
            if i % 200 == 0:
                print(i, len(rows), flush=True)
    output = "hourly_scores_input.parquet" if hourly else "scores_input.parquet"
    pd.DataFrame(matched).to_parquet(dest / output, index=False)


def audit_grids() -> None:
    """Independently verify one eligible orbit sample per year on the complete NOAA grid."""
    import xarray as xr
    from solar_download import acquire
    from solar_common import OUT

    dest = STORE / "wam_orbit/full_grid_audit"
    dest.mkdir(exist_ok=True)
    archived = pd.read_parquet(STORE / "wam_orbit/scores_input.parquet").dropna(
        subset=["model"]
    )
    orbit = (
        pd.read_parquet(WORK / "density_predictions.parquet")
        .drop_duplicates("target_time")
        .set_index("target_time")
    )
    result = []
    for y, p in archived.groupby(archived.target_time.dt.year):
        selected = p.sort_values(["target_time", "lead_hours"]).iloc[len(p) // 2]
        point = orbit.loc[selected.target_time]
        path = dest / f"{y}.nc"
        source = acquire(selected.url, path, b"CDF")
        if "error" in source:
            raise RuntimeError(source)
        with xr.open_dataset(path) as ds:
            den = ds.den.isel(time=0)
            den = xr.concat([den, den.isel(lon=0).expand_dims(lon=[360.0])], dim="lon")
            value = float(
                den.interp(
                    hlevs=point.altitude_km,
                    lat=point.latitude_deg,
                    lon=point.longitude_deg % 360,
                ).item()
            )
        np.testing.assert_allclose(value, selected.model, rtol=2e-6, atol=0)
        result.append(
            dict(
                year=y,
                target_time=selected.target_time,
                issue_time=selected.issue_time,
                full_grid_density=value,
                range_density=selected.model,
                **source,
            )
        )
    pd.DataFrame(result).to_csv(OUT / "wam_interpolation_check.csv", index=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-grids", action="store_true")
    parser.add_argument("--hourly", action="store_true")
    args = parser.parse_args()
    if args.verify_grids:
        audit_grids()
    else:
        run(args.hourly)
