"""Download every available ESA GRACE-FO satellite 1 daily density CDF through cutoff."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import re
import shutil
from urllib.parse import quote
from solar_download import ROOT, STORE, END, acquire

BASE = "https://swarm-diss.eo.esa.int/"


def run() -> None:
    dest = STORE / "gracefo"
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    for y in (2026, 2025, 2024):
        listing = dest / f"esa_index_{y}.json"
        key = quote(f"swarm/Multimission/GRACE-FO/DNS/Sat_1/{y}", safe="")
        result = acquire(
            f"{BASE}?do=list&maxfiles=1000&pos=0&file={key}", listing, b'"results"'
        )
        if "error" in result:
            raise RuntimeError(result)
        days = {}
        for entry in json.loads(listing.read_text())["results"]:
            match = re.fullmatch(
                r"GF_OPER_DNS1ACC_2__(\d{8})T000000_\1T235959_(\d{4})\.cdf",
                entry["name"],
            )
            if match:
                day = datetime.strptime(match[1], "%Y%m%d").date()
                if day <= END and (
                    day not in days or days[day]["name"] < entry["name"]
                ):
                    days[day] = entry
        files.extend(sorted(days.items()))

    def fetch(item: tuple) -> dict:
        day, entry = item
        name = entry["name"]
        url = BASE + "?do=download&file=" + quote(entry["path"], safe="")
        local = ROOT / "data/experiments/dtm2020_jb2008_v1/gracefo" / name
        if local.exists() and not (dest / name).exists():
            shutil.copyfile(local, dest / name)
        return dict(
            date=str(day), **acquire(url, dest / name, bytes.fromhex("cdf30001"))
        )

    with ThreadPoolExecutor(max_workers=10) as pool:
        records = []
        for i, row in enumerate(pool.map(fetch, files)):
            records.append(row)
            if i % 100 == 0:
                print(i, len(files), flush=True)
    (dest / "sources.json").write_text(json.dumps(records, indent=2) + "\n")
    print(sum("sha256" in r for r in records), len(records))


if __name__ == "__main__":
    run()
