"""USGS three-station, one-minute Dst from ground magnetometers."""
from datetime import datetime, timedelta

import pandas as pd
import requests

from clio.providers._contract import sample, samples_frame

URL = 'https://geomag.usgs.gov/ws/data/'


def parse_records(payload: dict) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise ValueError('Expected USGS Dst timeseries')
    times = payload.get('times')
    channels = payload.get('values')
    if not isinstance(times, list) or not isinstance(channels, list):
        raise ValueError('Unexpected USGS Dst response')
    channel = next((entry for entry in channels if isinstance(entry, dict) and entry.get('id') == 'Dst3'), None)
    if channel is None or not isinstance(channel.get('values'), list) or len(times) != len(channel['values']):
        raise ValueError('Missing or misaligned USGS Dst3 channel')
    records = []
    for stamp, value in zip(times, channel['values'], strict=True):
        at = pd.to_datetime(stamp, utc=True, errors='coerce')
        if pd.isna(at) or at != at.floor('min'):
            raise ValueError('Invalid USGS Dst3 time')
        # The service pads the requested time range with nulls up to its end.
        if value is not None:
            records.append(sample('dst', at, value))
    return samples_frame(records)


def fetch_records(start: datetime, end: datetime) -> pd.DataFrame:
    # Re-read recent minutes to capture delayed ground station data and revisions.
    start = max(start, end - timedelta(hours=6))
    params = dict(id='USGS', elements='Dst3', type='variation', sampling_period=60,
                  format='json', starttime=start.isoformat(), endtime=end.isoformat())
    response = requests.get(URL, params=params, timeout=(5, 25))
    response.raise_for_status()
    return parse_records(response.json())
