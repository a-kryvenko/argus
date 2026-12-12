"""Observed F10.7 flux from NOAA SWPC, preserving source timestamps."""
import pandas as pd
import requests
from clio.providers._contract import in_range, sample, samples_frame

F10_7_FLUX_URL = "https://services.swpc.noaa.gov/json/f107_cm_flux.json"


def fetch_f107(start, end) -> pd.DataFrame:
    r = requests.get(F10_7_FLUX_URL, timeout=60)
    r.raise_for_status()
    records = r.json()
    frame = samples_frame(
        sample('f10_7', row['time_tag'], row.get('flux'))
        for row in records if row.get('time_tag')
    )
    return in_range(frame, start, end)
