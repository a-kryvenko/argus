"""Observed F10.7 from CelesTrak.

Format: https://celestrak.org/SpaceData/SpaceWx-format.php
"""
from io import StringIO

import numpy as np
import pandas as pd
import requests
from clio.backfill.providers._contract import (
    download_once,
    in_range,
    sample,
    samples_frame,
)

CELESTRAK_HISTORY_URL = 'https://celestrak.org/SpaceData/SW-All.csv'
FLUX = 'F10.7_OBS'


def parse_celestrak_f107(text: str) -> pd.DataFrame:
    raw = pd.read_csv(StringIO(text))
    required = {'DATE', 'F10.7_DATA_TYPE', FLUX}
    if not required.issubset(raw.columns):
        raise ValueError('Unexpected CelesTrak CSV format; missing: ' + ', '.join(sorted(required - set(raw.columns))))
    # Forecasts and interpolated daily flux are not observed measurements.
    raw = raw.loc[raw['F10.7_DATA_TYPE'].eq('OBS')].copy()
    dates = pd.to_datetime(raw.DATE, format='%Y-%m-%d', utc=True)
    if dates.duplicated().any():
        raise ValueError('Duplicate observation dates in CelesTrak CSV')
    # Ottawa used 17 UT; Penticton has used 20 UT since June 1991.
    hours = np.where(dates < pd.Timestamp('1991-06-01', tz='UTC'), 17, 20)
    observed_at = dates + pd.to_timedelta(hours, unit='h')
    return samples_frame(
        sample('f10_7', at, None if pd.isna(value) else value,
               flagged=pd.notna(numeric) and numeric <= 0)
        for at, value, numeric in zip(observed_at, raw[FLUX], pd.to_numeric(raw[FLUX], errors='coerce'), strict=True)
    )


def _download() -> pd.DataFrame:
    response = requests.get(CELESTRAK_HISTORY_URL, timeout=120)
    response.raise_for_status()
    return parse_celestrak_f107(response.text)


def fetch_history(start, end) -> pd.DataFrame:
    return in_range(download_once(_download), start, end)
