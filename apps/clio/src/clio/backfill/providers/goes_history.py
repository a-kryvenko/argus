"""Science-quality NOAA GOES-R EUVS/XRS archive.

Uses annual minute EUVS files and mission-length daily XRS-B background files.
See the NOAA GOES-R EUVS and XRS L2 product guides in the archive docs directory.
"""
from __future__ import annotations

import json
import logging
import re
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from email.utils import formatdate
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ARCHIVE_URL = "https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/goes/"
EUVS_PRODUCT = "euvs-l2-avg1m"
XRS_PRODUCT = "xrsf-l2-bkd1d"
EUVS_LINE_COLUMNS = {
    "256": "goes_euv_256",
    "284": "goes_euv_284",
    "304": "goes_euv_304",
    "1175": "goes_euv_1175",
    "1216": "goes_lya_1216",
    "1335": "goes_euv_1335",
    "1405": "goes_euv_1405",
    "mgii_index": "goes_mgii_index",
}
# NOAA's current annual EUVS files are at most about 41 MB.
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_CACHE_BYTES = 256 * 1024 * 1024
CACHE_AGE_SECONDS = 14 * 86400
REVALIDATE_SECONDS = 86400
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GoesArchiveFile:
    satellite: int
    product: str
    url: str
    year: int | None = None


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for name, value in attrs if name == "href" and value)


def archive_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def discover_goes_history(
    years: Sequence[int],
    satellites: Sequence[int],
    session: requests.Session,
    *,
    archive_url: str = ARCHIVE_URL,
) -> list[GoesArchiveFile]:
    """Discover the newest published file versions without hardcoding versions.

    Missing annual files/404 directories mean unavailable coverage, not a reason
    to substitute operational data. Other HTTP failures propagate.
    """
    files = []
    for satellite in satellites:
        for product in (EUVS_PRODUCT, XRS_PRODUCT):
            directory = f"{archive_url.rstrip('/')}/goes{satellite}/l2/data/{product}_science/"
            response = session.get(directory, timeout=(20, 120))
            if response.status_code == 404:
                logger.warning("No science-quality archive at %s", directory)
                continue
            response.raise_for_status()
            parser = _Links()
            parser.feed(response.text)
            span = r"y(?P<year>\d{4})" if product == EUVS_PRODUCT else r"s(?P<start>\d{8})_e(?P<end>\d{8})"
            pattern = re.compile(rf"sci_{product}_g{satellite}_{span}_v(?P<version>\d+(?:-\d+)*)\.nc")
            candidates = {}
            for link in parser.links:
                # Only accept bare archive filenames, not paths or external links.
                match = pattern.fullmatch(link)
                if not match:
                    continue
                year = int(match["year"]) if product == EUVS_PRODUCT else None
                if year is not None and year not in years:
                    continue
                version = tuple(int(part) for part in match["version"].split("-"))
                rank = (version, match["end"] if year is None else "")
                if year not in candidates or rank > candidates[year][0]:
                    candidates[year] = (rank, link)
            files.extend(
                GoesArchiveFile(satellite, product, urljoin(directory, link), year)
                for year, (_, link) in candidates.items()
            )
    return files


def _http_metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + '.http.json')


def _last_archive_check(path: Path) -> float:
    try:
        return _http_metadata_path(path).stat().st_mtime
    except FileNotFoundError:
        return path.stat().st_mtime


def prune_archive_cache(cache_dir: Path) -> None:
    now = time.time()
    entries, total = [], 0
    for path in cache_dir.glob('*.nc'):
        stamp, size = _last_archive_check(path), path.stat().st_size
        entries.append((stamp, size, path))
        total += size
    for stamp, size, path in sorted(entries):
        if now - stamp > CACHE_AGE_SECONDS or total > MAX_CACHE_BYTES:
            path.unlink(missing_ok=True)
            _http_metadata_path(path).unlink(missing_ok=True)
            total -= size
    for path in cache_dir.glob('*.part'):
        if now - path.stat().st_mtime > REVALIDATE_SECONDS:
            path.unlink(missing_ok=True)


def cache_archive_file(
    source: GoesArchiveFile,
    cache_dir: Path,
    session: requests.Session,
    *,
    refresh: bool = False,
    refresh_after: int = 0,
) -> Path:
    """Cache complete NetCDF downloads atomically; reuse them after interruption."""
    import xarray as xr

    path = cache_dir / Path(urlparse(source.url).path).name
    cache_dir.mkdir(parents=True, exist_ok=True)
    if path.is_file() and (not refresh or time.time() - _last_archive_check(path) < refresh_after):
        with xr.open_dataset(path, engine="h5netcdf"):
            pass
        return path
    temporary = None
    try:
        headers = {}
        metadata_path = _http_metadata_path(path)
        if path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text())
            except (FileNotFoundError, ValueError):
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            if metadata.get('etag'):
                headers['If-None-Match'] = metadata['etag']
            headers['If-Modified-Since'] = metadata.get('last_modified') or formatdate(path.stat().st_mtime, usegmt=True)
        options = {'headers': headers} if headers else {}
        with session.get(source.url, stream=True, timeout=(20, 120), **options) as response:
            if response.status_code == 304 and path.is_file():
                with xr.open_dataset(path, engine='h5netcdf'):
                    pass
                metadata_path.touch()
                return path
            response.raise_for_status()
            content_length = response.headers.get('Content-Length')
            if isinstance(content_length, str) and content_length.isdigit() and int(content_length) > MAX_ARCHIVE_BYTES:
                raise ValueError(f'{path.name}: archive exceeds {MAX_ARCHIVE_BYTES} bytes')
            logger.info("Downloading GOES archive %s", path.name)
            with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                size = 0
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    size += len(chunk)
                    if size > MAX_ARCHIVE_BYTES:
                        raise ValueError(f'{path.name}: archive exceeds {MAX_ARCHIVE_BYTES} bytes')
                    stream.write(chunk)
            metadata = {name: value for name, header in [('etag', 'ETag'), ('last_modified', 'Last-Modified')]
                        if isinstance(value := response.headers.get(header), str) and value}
        # Never promote an interrupted download or an HTML error page to cache.
        with xr.open_dataset(temporary, engine="h5netcdf"):
            pass
        temporary.replace(path)
        metadata_path.write_text(json.dumps(metadata))
        prune_archive_cache(cache_dir)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return path


def read_euvs_archive(path: Path, satellite: int, *, days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Read usable measured line irradiances and standardized Mg II."""
    import xarray as xr

    mapping = {f"irr_{line}": column for line, column in EUVS_LINE_COLUMNS.items()
               if line != "mgii_index"}
    flags = [f"{name}_flag" for name in mapping] + ["MgII_flag"]
    with xr.open_dataset(path, engine="h5netcdf") as data:
        required = [*mapping, *flags, "MgII_standard", "au_factor", "geocorona_flag"]
        missing = set(required).difference(data.variables)
        if missing:
            raise ValueError(f"{path.name}: missing EUVS variables {sorted(missing)}")
        if data.attrs.get("platform") != f"g{satellite}":
            raise ValueError(f"{path.name}: unexpected satellite platform")
        selected = data[required]
        if days is not None:
            dates = pd.to_datetime(selected.time.values, utc=True).normalize()
            matches = np.flatnonzero(dates.isin(days))
            window = slice(matches[0], matches[-1] + 1) if matches.size else slice(0, 0)
            selected = selected.isel(time=window)
        frame = selected.to_dataframe().reset_index().rename(columns={
            "time": "timestamp", "MgII_standard": "goes_mgii_index",
            "au_factor": "goes_au_factor", **mapping,
        })
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    if days is not None:
        frame = frame.loc[frame.timestamp.dt.normalize().isin(days)].copy()
    numeric = [*mapping.values(), "goes_mgii_index", "goes_au_factor"]
    frame[numeric] = frame[numeric].astype(float)
    for original, column in {**mapping, 'MgII': 'goes_mgii_index'}.items():
        values = frame[column]
        valid = (frame[original + '_flag'].eq(0) & frame.geocorona_flag.eq(0)
                 & np.isfinite(values) & values.ge(0))
        frame[column] = values.where(valid)
    frame = frame.loc[np.isfinite(frame.goes_au_factor) & frame.goes_au_factor.gt(0)]
    frame = frame.dropna(subset=[*mapping.values(), 'goes_mgii_index'], how='all').copy()
    frame["goes_euvs_satellite"] = np.int16(satellite)
    return frame.drop(columns=[*flags, "geocorona_flag"]).sort_values("timestamp").reset_index(drop=True)


def read_xrs_archive(path: Path, satellite: int) -> pd.DataFrame:
    """Read daily XRS-B background (not the daily mean), retaining its UTC day."""
    import xarray as xr

    with xr.open_dataset(path, engine="h5netcdf") as data:
        if data.attrs.get("platform") != f"g{satellite}":
            raise ValueError(f"{path.name}: unexpected satellite platform")
        frame = data[["bkd1d_xrsb_flux", "bkd1d_xrsb_flag"]].to_dataframe().reset_index()
    frame = frame.loc[frame.bkd1d_xrsb_flag.eq(0) & np.isfinite(frame.bkd1d_xrsb_flux) & frame.bkd1d_xrsb_flux.ge(0)].copy()
    frame = frame.rename(columns={"time": "goes_xray_background_timestamp", "bkd1d_xrsb_flux": "goes_xray_background"})
    frame["goes_xray_background_timestamp"] = pd.to_datetime(frame["goes_xray_background_timestamp"], utc=True)
    frame["goes_xray_background"] = frame["goes_xray_background"].astype(float)
    frame["goes_xray_satellite"] = satellite
    return frame.drop(columns="bkd1d_xrsb_flag").drop_duplicates("goes_xray_background_timestamp", keep="last")


def join_archive_background(euvs: pd.DataFrame, xrs: pd.DataFrame) -> pd.DataFrame:
    """Use the preceding UTC day's background, which requires a completed day.

    Archive time labels the START of the background's measurement day. Attaching
    that day's final background to morning EUVS would leak later measurements.
    No background is propagated across missing days. Science-product publication
    latency itself is not simulated by this historical observation reconstruction.
    """
    frame = euvs.copy()
    frame["goes_xray_background_timestamp"] = frame.timestamp.dt.floor("D") - pd.Timedelta(days=1)
    frame = frame.merge(xrs, on="goes_xray_background_timestamp", how="left", validate="many_to_one")
    frame["goes_xray_satellite"] = frame["goes_xray_satellite"].astype("Int16")
    return frame


def select_satellite_records(frame: pd.DataFrame, satellites: Sequence[int]) -> pd.DataFrame:
    """One row per minute: complete measurements, available background, then satellite priority."""
    frame = frame.copy()
    variables = [name for name in EUVS_LINE_COLUMNS.values() if name in frame]
    frame['_complete'] = frame[variables].notna().all(axis=1)
    frame["_usable"] = np.isfinite(frame.goes_xray_background)
    frame["_priority"] = frame.goes_euvs_satellite.map({sat: i for i, sat in enumerate(satellites)})
    return frame.sort_values(
        ["timestamp", "_complete", "_usable", "_priority"], ascending=[True, False, False, True],
    ).drop_duplicates("timestamp").drop(columns=["_complete", "_usable", "_priority"]).reset_index(drop=True)


def iter_goes_history(
    files: Sequence[GoesArchiveFile],
    days: pd.DatetimeIndex,
    satellites: Sequence[int],
    cache_dir: Path,
    session: requests.Session,
    *,
    refresh: bool = False,
    refresh_after: int = 0,
) -> Iterator[pd.DataFrame]:
    """Download and normalize one year at a time to bound memory use."""
    xrs = {}
    active = {s.satellite for s in files if s.product == EUVS_PRODUCT and s.year in set(days.year)}
    background_days = set((days - pd.Timedelta(days=1)).normalize())
    for source in files:
        if source.product == XRS_PRODUCT and source.satellite in active:
            was_cached = (cache_dir / Path(urlparse(source.url).path).name).is_file()
            path = cache_archive_file(source, cache_dir, session)
            xrs[source.satellite] = read_xrs_archive(path, source.satellite)
            if refresh and was_cached and not background_days.issubset(set(
                    xrs[source.satellite].goes_xray_background_timestamp.dt.normalize().unique())):
                path = cache_archive_file(source, cache_dir, session, refresh=True, refresh_after=refresh_after)
                xrs[source.satellite] = read_xrs_archive(path, source.satellite)
    for year in sorted(set(days.year)):
        frames = []
        year_days = days[days.year == year].normalize()
        for source in files:
            if source.product != EUVS_PRODUCT or source.year != year:
                continue
            if source.satellite not in xrs:
                raise ValueError(f"No XRS background archive for GOES-{source.satellite}")
            was_cached = (cache_dir / Path(urlparse(source.url).path).name).is_file()
            path = cache_archive_file(source, cache_dir, session)
            euvs = read_euvs_archive(path, source.satellite, days=year_days)
            if refresh and was_cached and not set(year_days).issubset(set(euvs.timestamp.dt.normalize().unique())):
                path = cache_archive_file(source, cache_dir, session, refresh=True, refresh_after=refresh_after)
                euvs = read_euvs_archive(path, source.satellite, days=year_days)
            frames.append(join_archive_background(euvs, xrs[source.satellite]))
        if frames:
            yield select_satellite_records(pd.concat(frames, ignore_index=True), satellites)
