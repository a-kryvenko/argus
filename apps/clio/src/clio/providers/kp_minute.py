"""SWPC minute estimates of the current three-hour planetary Kp."""

import pandas as pd
import requests
from clio.providers._contract import in_range, sample, samples_frame

URL = 'https://services.swpc.noaa.gov/json/planetary_k_index_1m.json'
# GFZ standard ap equivalents indexed by thirds of Kp (Matzka et al., 2021, Table 3).
AP_BY_THIRD = (0, 2, 3, 4, 5, 6, 7, 9, 12, 15, 18, 22, 27, 32, 39,
               48, 56, 67, 80, 94, 111, 132, 154, 179, 207, 236, 300, 400)


def parse_records(payload: object) -> pd.DataFrame:
    if not isinstance(payload, list) or not payload:
        raise ValueError('Expected NOAA minute Kp records')
    records = []
    for row in payload:
        if not isinstance(row, dict) or not {'time_tag', 'estimated_kp'} <= row.keys():
            raise ValueError('Unexpected NOAA minute Kp schema')
        at = pd.to_datetime(row['time_tag'], utc=True, errors='coerce')
        if pd.isna(at) or at != at.floor('min'):
            raise ValueError('Invalid NOAA minute Kp time')
        kp = sample('kp', at, row['estimated_kp'])
        value = kp['value']
        ap = AP_BY_THIRD[round(value * 3)] if value is not None else None
        records.extend((kp, sample('ap', at, ap, flagged=kp['quality'] == 'flagged')))
    return samples_frame(records)


def fetch_records(start, end) -> pd.DataFrame:
    response = requests.get(URL, timeout=(5, 25))
    response.raise_for_status()
    return in_range(parse_records(response.json()), start, end)
