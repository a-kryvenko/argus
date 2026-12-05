"""Collect latest available 2026 GOES science-vintage inputs for verification."""

from dataclasses import asdict
import json
import sys
import pandas as pd
from solar_download import ROOT, STORE

sys.path.insert(0, str(ROOT / "apps/clio/src"))
from clio.providers.goes_history import (
    archive_session,
    discover_goes_history,
    iter_goes_history,
)


def run() -> None:
    dest = STORE / "goes_2026"
    dest.mkdir(exist_ok=True)
    session = archive_session()
    files = discover_goes_history([2026], [18, 16], session)
    (dest / "sources.json").write_text(
        json.dumps([asdict(f) for f in files], indent=2) + "\n"
    )
    if not files:
        raise ValueError("No available GOES files")
    days = pd.date_range("2026-01-01", "2026-12-04", tz="UTC")
    daily = [
        f.assign(goes_euvs_quality_valid=True)
        for f in iter_goes_history(files, days, [18, 16], dest, session)
    ]
    if not daily:
        raise ValueError("No GOES measurements")
    series = pd.concat(daily, ignore_index=True)
    series.to_parquet(dest / "goes.parquet", index=False)
    print(series.timestamp.min(), series.timestamp.max(), flush=True)


if __name__ == "__main__":
    run()
