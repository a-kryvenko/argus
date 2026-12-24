"""Normalized provider samples with explicit quality and source time."""
import math
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import cache

import pandas as pd
from clio.ingestion.utils.products import OBSERVATIONS

SAMPLE_COLUMNS = ['metric', 'observed_at', 'value', 'quality', 'spacecraft']
_downloads = ContextVar('archive_downloads', default=None)


@contextmanager
def archive_downloads():
    """Reuse whole-file downloads within one backfill, including date chunks."""
    retrieve = cache(lambda fetch, *args: fetch(*args))
    token = _downloads.set(retrieve)
    try:
        yield
    finally:
        _downloads.reset(token)


def download_once(fetch, *args):
    retrieve = _downloads.get()
    return fetch(*args) if retrieve is None else retrieve(fetch, *args)


def in_range(frame: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    return frame.loc[frame.observed_at.ge(start) & frame.observed_at.lt(end)].copy()


def sample(metric, observed_at, raw, *, flagged=False, spacecraft=None):
    """Preserve an explicit provider rejection at its observation time."""
    try:
        value = float(raw) if raw is not None and not isinstance(raw, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        value = math.nan
    quality = 'flagged' if flagged or (raw is not None and not OBSERVATIONS[metric].accepts(value)) else None
    if raw is None and quality is None:
        quality = 'missing'
    return {'metric': metric, 'observed_at': observed_at, 'value': None if quality else value,
                'quality': quality, 'spacecraft': spacecraft}


def samples_frame(records):
    frame = pd.DataFrame(records, columns=SAMPLE_COLUMNS)
    frame['observed_at'] = pd.to_datetime(frame.observed_at, utc=True)
    return frame.dropna(subset=['observed_at']).drop_duplicates(['metric', 'observed_at'], keep='last').sort_values(
        'observed_at', kind='stable').reset_index(drop=True)
