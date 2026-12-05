"""Collect archived 45-day NOAA forecasts, PRF receipt proxies, and SET hourly DTC."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
import json
from urllib.request import Request, urlopen
from solar_download import STORE, END, acquire

BASE = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/45_day_forecast"


def run() -> None:
    dest = STORE / "fortyfive"
    dest.mkdir(exist_ok=True)
    files = []
    start = date(2026, 1, 1)

    def get(n: int) -> dict:
        day = start + timedelta(days=n)
        name = f"45_day_forecast_{day:%Y%m%d}.json"
        return acquire(f"{BASE}/{day:%Y/%m}/{name}", dest / name, b"45 Day Forecast")

    with ThreadPoolExecutor(max_workers=8) as pool:
        files = list(pool.map(get, range((END - start).days + 1)))
    (dest / "sources.json").write_text(json.dumps(files, indent=2) + "\n")

    def stamp(row: dict) -> dict:
        if "sha256" not in row:
            return row
        with urlopen(Request(row["url"], method="HEAD"), timeout=20) as r:
            return dict(
                row,
                modified=parsedate_to_datetime(r.headers["last-modified"]).isoformat(),
            )

    with ThreadPoolExecutor(max_workers=5) as pool:
        weekly = list(
            pool.map(stamp, json.loads((STORE / "weekly/sources.json").read_text()))
        )
    (STORE / "weekly/issue_times.json").write_text(json.dumps(weekly, indent=2) + "\n")
    dtc = acquire(
        "https://sol.spacenvironment.net/JB2008/indices/DTCFILE.TXT",
        STORE / "DTCFILE.TXT",
        b"DTC",
    )
    (STORE / "dtc_source.json").write_text(json.dumps(dtc, indent=2) + "\n")
    print(len([r for r in files if "sha256" in r]), len(weekly), dtc)


if __name__ == "__main__":
    run()
