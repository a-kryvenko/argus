"""Response schemas for the Clio HTTP API."""

from typing import Literal

from common.data.files import FileReference
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, create_model

from clio.observation_files import RawObservationFile
from clio.observationcatalog import (
    DONKI_ENDPOINTS,
    HOURLY_HISTORY_METRICS,
    HOURLY_MODEL_METRICS,
)


class WireModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Success[T](WireModel):
    success: Literal[True]
    data: T
    error: None


class ErrorDetail(WireModel):
    code: str
    message: str


class ErrorResponse(WireModel):
    success: Literal[False]
    error: ErrorDetail


class MeasurementPoint(WireModel):
    observed_at: AwareDatetime
    value: float | None
    source_product: str | None = None
    spacecraft: str | None = None
    received_at: AwareDatetime | None = None
    quality: str | None = None


class Latest(WireModel):
    samples: dict[str, MeasurementPoint]


class OperationalSeries(WireModel):
    points: list[MeasurementPoint]
    resolution_seconds: int = Field(gt=0)
    time_basis: Literal['measurement']
    aggregation: Literal['source']


class HistoryTime(WireModel):
    time: AwareDatetime
    wind_time_basis: Literal['l1', 'near_earth', 'legacy'] | None = None


HistoryPoint = create_model(
    'HistoryPoint',
    __base__=HistoryTime,
    **{metric: (float | None, None) for metric in (*HOURLY_HISTORY_METRICS, *HOURLY_MODEL_METRICS)},
)


class History(WireModel):
    interval: Literal['1h']
    points: list[HistoryPoint]


class SourcePoll(WireModel):
    endpoint: Literal[*DONKI_ENDPOINTS]
    received_at: AwareDatetime
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    file: FileReference


class EventInputsResponse(WireModel):
    schema_version: Literal[5]
    read_at: AwareDatetime
    polls: list[SourcePoll]


CONTRACTS = {
    'files': Success[list[RawObservationFile]],
    'solar-wind-events': EventInputsResponse,
    'history': Success[History],
    'latest': Success[Latest],
    'operational': Success[dict[str, OperationalSeries]],
    'error': ErrorResponse,
}


