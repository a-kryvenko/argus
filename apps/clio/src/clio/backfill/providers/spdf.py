import tempfile
from datetime import datetime, timedelta

import cdflib
import numpy as np
import pandas as pd
import requests
from clio.backfill.providers._contract import sample, samples_frame

SOLAR_WIND_URL_PATTERN = "https://spdf.gsfc.nasa.gov/pub/data/ace/swepam/level_2_cdaweb/swe_k0/{year}/ac_k0_swe_{ymd}_v01.cdf"

def _values(cdf, name):
    """Mask CDF fill values and validity bounds before hourly resampling."""
    values = np.asarray(cdf.varget(name), dtype=float)
    attrs = cdf.varattsget(name)
    valid = np.isfinite(values)
    if 'FILLVAL' in attrs:
        valid &= values != attrs['FILLVAL']
    if 'VALIDMIN' in attrs:
        valid &= values >= attrs['VALIDMIN']
    if 'VALIDMAX' in attrs:
        valid &= values <= attrs['VALIDMAX']
    return np.where(valid, values, np.nan)

def fetch_history(start_date: datetime, end_date: datetime):
    """Hourly plasma samples, independent of magnetic archive availability."""
    frames = []
    day = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < end_date:
        cdf = _load_cdf_from_url(SOLAR_WIND_URL_PATTERN.format(
            year=day.strftime('%Y'), ymd=day.strftime('%Y%m%d')))
        if cdf is not None:
            frames.append(_swepam_dataframe(cdf))
        day += timedelta(days=1)
    if not frames:
        return samples_frame([])
    frame = pd.concat(frames, ignore_index=True).sort_values('timestamp')
    frame = frame.drop_duplicates('timestamp', keep='last').set_index('timestamp')
    # Reject fill values before selecting an hourly sample; do not allow a
    # sentinel to mask a later valid observation in the same hour.
    frame[['v', 'n', 't']] = frame[['v', 'n', 't']].where(frame[['v', 'n', 't']] >= 0)
    grouped = frame.resample('1h')
    hourly = grouped.first().loc[grouped.size().gt(0)]
    return samples_frame(
        sample(metric, at, None if pd.isna(value) else value, flagged=pd.isna(value))
        for metric in ('v', 'n', 't')
        for at, value in hourly[metric].items() if start_date <= at < end_date
    )

def _load_cdf_from_url(url: str):
    r = requests.get(url, timeout=60)
    if r.status_code == 404:
        print("missing:", url)
        return None

    r.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=".cdf") as temporary:
        temporary.write(r.content)
        temporary.flush()
        return cdflib.CDF(temporary.name)

def _swepam_dataframe(cdf):
    times = cdflib.cdfepoch.to_datetime(
        cdf.varget("Epoch")
    )
    df = pd.DataFrame({
        "timestamp": times,
        "v": _values(cdf, "Vp"),
        "n": _values(cdf, "Np"),
        "t": _values(cdf, "Tpr")
    })
    df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    return df
