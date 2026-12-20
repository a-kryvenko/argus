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
    nrt: bool
    browse: bool


_catalog = json.loads(files(__package__).joinpath('catalog.json').read_text(encoding='utf-8'))
METRICS = {row['id']: row for row in _catalog['metrics']}
HOURLY_HISTORY_METRICS = tuple(_catalog['hourly_history_metrics'])
# Total field strength is derived when serving history.
NORMALIZED_METRICS = tuple(metric for metric in HOURLY_HISTORY_METRICS if metric != 'bt')
SDO_CHANNELS = {row['id']: SDOChannel(**row) for row in _catalog['sdo_channels']}
SDO_BROWSE_CHANNEL_IDS = tuple(channel.id for channel in SDO_CHANNELS.values() if channel.browse)

DONKI_ENDPOINTS = tuple(_catalog['donki_endpoints'])
