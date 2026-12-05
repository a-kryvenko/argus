"""Collect daily issued RSGA and frozen input snapshots for the solar hindcast."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/mnt/accuracy_reach/solar"
BULLETINS = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/reports_solar_geophysical_activity"
SET = "https://sol.spacenvironment.net/JB2008/indices/SOLFSMY.TXT"
FLUX = "https://celestrak.org/SpaceData/SW-All.csv"
END = date(2026, 12, 4)


def acquire(url: str, dest: Path, marker: bytes) -> dict:
    if dest.exists() and marker in dest.read_bytes():
        return dict(
            url=url, name=dest.name, sha256=sha256(dest.read_bytes()).hexdigest()
        )
    message = ""
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "Argus-Research/1.0"})
            with urlopen(request, timeout=16) as response:
                body = response.read()
            if marker not in body:
                raise ValueError("Missing expected content")
            temp = dest.with_suffix(".partial")
            temp.write_bytes(body)
            temp.replace(dest)
            return dict(url=url, name=dest.name, sha256=sha256(body).hexdigest())
        except (HTTPError, URLError, TimeoutError, ValueError, OSError) as exc:
            message = str(exc)
            if isinstance(exc, HTTPError) and exc.code in (403, 404, 410):
                break
            time.sleep(attempt + 1)
    return dict(url=url, name=dest.name, error=message)


def download() -> None:
    cache = STORE / "rsga"
    cache.mkdir(parents=True, exist_ok=True)
    for path in (
        ROOT / "data/experiments/operational-mode-comparison-2026-11-26/rsga"
    ).glob("*.txt"):
        if not (cache / path.name).exists():
            shutil.copyfile(path, cache / path.name)
    first = date(
        2023, 11, 25
    )  # Covers all daily lags before the first verification target.
    dates = [first + timedelta(days=n) for n in range((END - first).days + 1)]

    def bulletin(day: date) -> dict:
        name = f"{day:%Y%m%d}RSGA.txt"
        return acquire(f"{BULLETINS}/{day:%Y/%m}/{name}", cache / name, b":Issued:")

    snapshots = [
        acquire(SET, STORE / "SOLFSMY.TXT", b"JulianDay"),
        acquire(FLUX, STORE / "SW-All.csv", b"F10.7_OBS"),
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(bulletin, dates))
    (STORE / "sources.json").write_text(
        json.dumps(snapshots + records, indent=2) + "\n"
    )
    print(
        f"{sum('sha256' in row for row in records)}/{len(records)} archived bulletins; snapshots {snapshots}",
        flush=True,
    )


if __name__ == "__main__":
    download()
