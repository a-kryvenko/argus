"""Download dated SWPC Kp bulletins and preserve their issue-time evidence."""

import argparse
import calendar
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/mnt/accuracy_reach/geomag/noaa"
NCEI = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/3day_forecast"
ISWA = "https://iswa.gsfc.nasa.gov/iswa_data_tree/index/geomagnetic/Forecast_Kp/NOAA-SWPC-3-day"
CACHED = ROOT / "data/revalidation/prepared/2026-11-26-kp-ap-v1/noaa/bulletins"


def fetch(url: str) -> bytes:
    for retry in range(3):
        try:
            with urlopen(url, timeout=30) as reply:
                return reply.read()
        except HTTPError as exc:
            if exc.code == 404 or retry == 2:
                raise
        except OSError:
            if retry == 2:
                raise


def list_month(month: tuple[int, int]) -> list[tuple[str, str]]:
    year, m = month
    ym = f"{year:04d}/{m:02d}"
    found = []
    slots = set()
    for base, pattern in [
        (NCEI, r"(\d{12}three_day_forecast\.txt)"),
        (ISWA, r"(\d{8}_\d{6}_3-day-forecast\.txt)"),
    ]:
        url = f"{base}/{ym}/"
        try:
            body = fetch(url).decode()
        except HTTPError as exc:
            if exc.code == 404:
                continue
            raise
        names = sorted(set(re.findall(f'href="{pattern}"', body)))
        if base == NCEI:
            found.extend((name, url + name) for name in names)
            slots = {name[:12] for name in names}
            if len(slots) == 2 * calendar.monthrange(year, m)[1]:
                break
        else:
            # Keep the first mirror capture of a missing semidiurnal release slot.
            # The parser separately verifies the issue timestamp printed in the text.
            for name in names:
                release_hour = name[9:13]
                slot = name[:8] + release_hour
                if release_hour in ("0030", "1230") and slot not in slots:
                    found.append((name, url + name))
                    slots.add(slot)
    return found


def download(item: tuple[str, str]) -> dict[str, str]:
    name, url = item
    dest = STORE / name
    if not dest.exists():
        cache = CACHED / name
        raw = cache.read_bytes() if cache.is_file() else fetch(url)
        if b":Issued:" not in raw or b"00-03UT" not in raw:
            raise ValueError(f"Invalid historical bulletin {url}")
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(dest)
    return {
        "name": name,
        "url": url,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 4))
    end = parser.parse_args().end
    months = [
        (year, month)
        for year in range(2024, end.year + 1)
        for month in range(1, 13)
        if date(year, month, 1) <= end
    ]
    STORE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(5) as pool:
        listings = list(pool.map(list_month, months))
    items = [
        item
        for listing in listings
        for item in listing
        if item[0][:8] <= end.strftime("%Y%m%d")
    ]
    items = list(dict(items).items())
    print("Bulletins listed:", len(items), flush=True)
    with ThreadPoolExecutor(10) as pool:
        manifest = list(pool.map(download, items))
    (STORE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Verified", len(manifest), "bulletins", flush=True)
