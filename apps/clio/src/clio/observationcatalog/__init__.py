"""Metric and SDO definitions for Clio."""
import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal


@dataclass(frozen=True)
class SDOChannel:
    id: str
    instrument: Literal['AIA', 'HMI']
    wavelength: int | None


_catalog = json.loads(files(__package__).joinpath('catalog.json').read_text(encoding='utf-8'))
METRICS = {row['id']: row for row in _catalog['metrics']}
HOURLY_HISTORY_METRICS = tuple(_catalog['hourly_history_metrics'])
# Total field strength is derived when serving history.
NORMALIZED_METRICS = tuple(metric for metric in HOURLY_HISTORY_METRICS if metric != 'bt')
# Scout identifiers mapped to public products, and each raw metric's feeds in priority order.
RAW_SOURCES = _catalog['raw_sources']
RAW_METRICS = _catalog['raw_metrics']
# Hourly model inputs served only on request.
HOURLY_MODEL_METRICS = tuple(_catalog['hourly_model_metrics'])
# Raw metrics whose hourly value is a stored file, mapped to public observation names.
FILE_METRICS = _catalog['file_metrics']
SDO_CHANNELS = {row['id']: SDOChannel(**row) for row in _catalog['sdo_channels']}

DONKI_SOURCES = _catalog['donki_sources']
DONKI_ENDPOINTS = tuple(DONKI_SOURCES)


def source_rank(metric: str, source: str) -> tuple[int, str]:
    """Sort key for competing raw feeds; uncatalogued feeds follow in name order."""
    sources = RAW_METRICS.get(metric, {}).get('sources', [])
    return (sources.index(source) if source in sources else len(sources)), source
