"""Pin monthly Earth CME Scoreboard and DONKI run versions used for the REACH benchmark."""

import calendar
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/mnt/accuracy_reach/events"
SCOREBOARD = "https://ccmc.gsfc.nasa.gov/CMESB-Earth/WS/get/predictions"
DONKI = "https://ccmc.gsfc.nasa.gov/DONKI-API/get/WSAEnlilSimulations"


def fetch(task: tuple[str, date, date]) -> dict:
    kind, first, last = task
    is_score = kind == "scoreboard"
    path = STORE / f"{kind}-{first:%Y%m}.json"
    params = (
        {
            "CMEtimeStart": first.isoformat(),
            "CMEtimeEnd": last.isoformat(),
            "skipNoArrivalObservedCMEs": "false",
            "closeOutCMEsOnly": "false",
            "format": "json",
        }
        if is_score
        else {"startDate": first.isoformat(), "endDate": last.isoformat()}
    )
    url = SCOREBOARD if is_score else DONKI
    with requests.Session() as s:
        s.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4,
                    backoff_factor=0.6,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        prepared = requests.Request("GET", url, params=params).prepare().url
        if not path.is_file():
            r = s.get(url, params=params, timeout=60)
            r.raise_for_status()
            if not isinstance(r.json(), list):
                raise ValueError(f"Unexpected payload at {r.url}")
            path.write_bytes(r.content)
    return dict(
        file=path.name,
        url=prepared,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=len(json.loads(path.read_bytes())),
    )


if __name__ == "__main__":
    STORE.mkdir(exist_ok=True, parents=True)
    windows = []
    for year in range(2023, 2027):
        for month in range(1, 13):
            start = date(year, month, 1)
            if not date(2023, 12, 1) <= start <= date(2026, 12, 4):
                continue
            end = min(
                date(year, month, calendar.monthrange(year, month)[1]),
                date(2026, 12, 4),
            )
            windows.extend((kind, start, end) for kind in ("scoreboard", "donki"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(fetch, windows))
    (STORE / "inventory.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(len(rows), "monthly source files")
