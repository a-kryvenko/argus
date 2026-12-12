"""Metric and SDO definitions shared by observation consumers."""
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
MODEL_INPUT_METRICS = tuple(metric for metric, definition in METRICS.items() if definition.get('model_input'))
HOURLY_HISTORY_METRICS = tuple(_catalog['hourly_history_metrics'])
SDO_CHANNELS = {row['id']: SDOChannel(**row) for row in _catalog['sdo_channels']}
SDO_BROWSE_CHANNEL_IDS = tuple(channel.id for channel in SDO_CHANNELS.values() if channel.browse)

DONKI_ENDPOINTS = tuple(_catalog['donki_endpoints'])
