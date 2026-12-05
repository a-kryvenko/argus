"""Extend versioned DONKI publication receipts for the CME speed and timing replays."""

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from notebooks.solar_research.proswin_check.cme.download import BASE, fetch

from .plasma_data import AS_OF, ROOT, digest

CACHE = ROOT / "data/mnt/accuracy_reach/plasma/donki_notifications"


def collect() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)

    def listing(start):
        end = min(start + pd.offsets.MonthBegin(1), AS_OF)
        return fetch(
            f"{BASE}?startDate={start:%Y-%m-%d}&endDate={end:%Y-%m-%d}",
            CACHE / f"list-{start:%Y-%m}.json",
        )

    def detail(row):
        key = f"{row['nuggetID']}/{row['nuggetVersionID']}"
        dest = CACHE / ("notification-" + key.replace("/", "-") + ".json")
        fetch(f"{BASE}/{key}", dest)
        return dest

    with ThreadPoolExecutor(max_workers=5) as pool:
        months = pd.date_range("2026-07-01", AS_OF.date(), freq="MS", tz="UTC")
        pages = pool.map(listing, months)
        entries = {
            r["id"]: r
            for page in pages
            for r in page
            if r.get("catalog") == "M2M_CATALOG"
            and any(e["type"] == "CME" for e in r.get("linkedEvents", []))
        }
        list(pool.map(detail, entries.values()))
    (CACHE / "manifest.json").write_text(
        json.dumps(
            {
                "source": BASE,
                "end": AS_OF.isoformat(),
                "files": {
                    p.name: digest(p)
                    for p in sorted(CACHE.glob("*.json"))
                    if p.name != "manifest.json"
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(len(entries), "versioned notifications")


if __name__ == "__main__":
    collect()
