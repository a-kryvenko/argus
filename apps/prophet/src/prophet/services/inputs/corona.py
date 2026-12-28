"""Coronal-hole wind descriptors from the latest GONG synoptic map in Clio."""
from datetime import datetime, timedelta

import httpx
import pandas as pd
from common.data.datamanager import temporary_file
from forecast.inputs import CoronalTrack
from forecast.observation_inputs import RawObservationFile

from prophet.services.inputs.clio import clio_timestamp, read_resource

MAX_AGE = timedelta(days=4)


def read_coronal_track(client: httpx.Client, as_of: datetime) -> CoronalTrack:
    from forecast_core.inference.plasma.speed.corona import coronal_track, read_map

    rows = read_resource(client, '/internal/v1/files', observation='gong',
                         start=clio_timestamp(as_of - MAX_AGE), end=clio_timestamp(as_of))
    if not rows:
        raise ValueError('No GONG synoptic map in the last four days')
    latest = max((RawObservationFile.model_validate(row) for row in rows), key=lambda row: row.observed_at)
    with temporary_file(latest.file) as path:
        values = coronal_track(read_map(path), pd.Timestamp(latest.observed_at))
    return CoronalTrack(observed_at=latest.observed_at, sha256=latest.sha256,
                        values=[[[None if pd.isna(x) else float(x) for x in row] for row in field] for field in values])
