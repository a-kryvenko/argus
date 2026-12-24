"""Observed daily solar flux from GFZ."""
from io import StringIO

import pandas as pd
import requests
from clio.backfill.providers._contract import (
    download_once,
    in_range,
    sample,
    samples_frame,
)

GFZ_URL = "https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"


def parse_gfz_f107(text: str) -> pd.DataFrame:
    """GFZ daily format: date, indices, F10.7 observed/adjusted, definitive flag.

    Use observed flux (third column from the end), not adjusted flux or Ap.
    Format: https://kp.gfz.de/en/data
    """
    raw = pd.read_csv(StringIO(text), sep=r"\s+", comment="#", header=None)
    if raw.shape[1] != 28:
        raise ValueError("Unexpected GFZ daily-index format (expected 28 columns)")
    dates = pd.to_datetime({'year': raw[0], 'month': raw[1], 'day': raw[2]}, utc=True) + pd.Timedelta(hours=12)
    return samples_frame(
        sample('f10_7', at, None if pd.isna(value) else value, flagged=pd.notna(numeric) and numeric <= 0)
        for at, value, numeric in zip(dates, raw[25], pd.to_numeric(raw[25], errors='coerce'), strict=True)
    )

def _download() -> pd.DataFrame:
    response = requests.get(GFZ_URL, timeout=120)
    response.raise_for_status()
    return parse_gfz_f107(response.text)


def fetch_history(start, end) -> pd.DataFrame:
    return in_range(download_once(_download), start, end)
