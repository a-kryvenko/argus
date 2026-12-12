"""Wire models shared by the Go API checks and Python consumers."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, create_model

from clio_contracts.observation_files import RawObservationFile
from clio_contracts.observationcatalog import HOURLY_HISTORY_METRICS
from clio_contracts.sdo_browse import SDOBrowseCatalog
from clio_contracts.solar_wind_events import (
    DonkiEndpoint,
    EnlilArrivalInput,
    EventInputs,
    SolarWindEvent,
    SourcePoll,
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
    **{metric: (float | None, None) for metric in HOURLY_HISTORY_METRICS},
)


class History(WireModel):
    interval: Literal['1h']
    points: list[HistoryPoint]


class PollAttempt(WireModel):
    received_at: AwareDatetime
    error: str | None
    last_success_at: AwareDatetime | None


class EventInputsResponse(EventInputs):
    model_config = ConfigDict(extra='forbid')

    schema_version: Literal[2]
    polls: list[SourcePoll]
    events: list[SolarWindEvent]
    enlil_arrivals: list[EnlilArrivalInput]
    latest_attempts: dict[DonkiEndpoint, PollAttempt]


CONTRACTS = {
    'files': Success[list[RawObservationFile]],
    'solar-wind-events': EventInputsResponse,
    'sdo': Success[SDOBrowseCatalog],
    'history': Success[History],
    'latest': Success[Latest],
    'operational': Success[dict[str, OperationalSeries]],
    'error': ErrorResponse,
}


