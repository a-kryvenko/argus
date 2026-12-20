"""DONKI source snapshots and normalized ENLIL inputs."""
from typing import Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_validator,
)

from clio.observationcatalog import DONKI_ENDPOINTS

__all__ = ['ArrivalSourceReceipt', 'DonkiEndpoint', 'EnlilArrivalInput', 'EventInputs', 'SolarWindEvent', 'SourcePoll']

DonkiEndpoint = Literal[*DONKI_ENDPOINTS]


class ArrivalSourceReceipt(BaseModel):
    poll_id: UUID
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    received_at: AwareDatetime


class SolarWindEvent(BaseModel):
    model_config = ConfigDict(extra='forbid')
    event_id: str
    kind: Literal['cme', 'hss', 'interplanetary_shock', 'solar_wind_disturbance']
    status: Literal['detected', 'predicted_hit', 'no_predicted_hit', 'prediction_elapsed', 'observed']
    source: Literal['DONKI', 'DONKI/WSA-ENLIL', 'ARGUS']
    source_ids: list[str] = Field(default_factory=list)
    source_url: str | None = None
    available_at: AwareDatetime
    observed_at: AwareDatetime | None = None
    model_completed_at: AwareDatetime | None = None
    arrival_at: AwareDatetime | None = None
    arrival_target: Literal['Earth'] | None = None
    duration_hours: FiniteFloat | None = Field(default=None, gt=0)
    glancing_blow: bool | None = None
    minor_impact: bool | None = None
    simulation_id: str | None = None
    initial_speed_km_s: FiniteFloat | None = Field(default=None, gt=0)
    arrival_model: str | None = None
    arrival_method: str | None = None
    arrival_receipts: list[ArrivalSourceReceipt] = Field(default_factory=list)
    arrival_window_start: AwareDatetime | None = None
    arrival_window_end: AwareDatetime | None = None

    @model_validator(mode='after')
    def ordered_arrival_window(self):
        if (self.arrival_window_start is not None or self.arrival_window_end is not None) and (
            self.arrival_at is None or self.arrival_window_start is None or self.arrival_window_end is None
            or not self.arrival_window_start <= self.arrival_at <= self.arrival_window_end
        ):
            raise ValueError('Invalid CME arrival window')
        return self


class SourcePoll(BaseModel):
    endpoint: DonkiEndpoint
    poll_id: UUID
    received_at: AwareDatetime
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    request_start: AwareDatetime
    request_end: AwareDatetime
    record_count: int | None = Field(default=None, ge=0)
    # Raw records are accepted for collection and legacy replay, never emitted.
    records: list[dict] = Field(default_factory=list, exclude=True)


class EnlilArrivalInput(BaseModel):
    """External model output supplied by Clio, before Prophet's forecast policy."""
    model_config = ConfigDict(extra='forbid')
    simulation_id: str
    cme_ids: list[str] = Field(default_factory=list)
    available_at: AwareDatetime
    model_completed_at: AwareDatetime
    earth_arrival_at: AwareDatetime | None = None
    source_url: str | None = None
    duration_hours: FiniteFloat | None = Field(default=None, gt=0)
    glancing_blow: bool | None = None
    minor_impact: bool | None = None
    receipts: list[ArrivalSourceReceipt] = Field(default_factory=list)
    invalid_reason: str | None = None


class EventInputs(BaseModel):
    schema_version: Literal[1, 2] = 1
    read_at: AwareDatetime
    polls: list[SourcePoll] = Field(default_factory=list)
    events: list[SolarWindEvent] | None = None
    # None identifies legacy snapshots; [] means the new Clio contract has no predictions.
    enlil_arrivals: list[EnlilArrivalInput] | None = None
    latest_attempts: dict[str, dict] = Field(default_factory=dict)
