"""Validate provider samples at the collection boundary."""

import pandas as pd

from clio.ingestion.utils.products import OBSERVATIONS


def clean_records(frame, start, end, metrics):
    frame = frame.copy()
    frame['observed_at'] = pd.to_datetime(frame.observed_at, utc=True)
    frame['value'] = pd.to_numeric(frame.value, errors='coerce')
    def accepts(row):
        if row.metric not in metrics:
            return False
        if getattr(row, 'quality', None) in ('flagged', 'missing'):
            return pd.isna(row.value)
        return OBSERVATIONS[row.metric].accepts(row.value)

    valid = pd.Series([accepts(row) for row in frame.itertuples(index=False)],
                      index=frame.index, dtype=bool)
    return frame.loc[(frame.observed_at >= start) & (frame.observed_at < end) & valid].copy()
