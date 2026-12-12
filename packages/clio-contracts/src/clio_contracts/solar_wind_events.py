"""DONKI source snapshots and normalized ENLIL inputs."""
from typing import Literal
from uuid import UUID

from common.schemas.solar_wind_events import ArrivalSourceReceipt, SolarWindEvent
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
)

from clio_contracts.observationcatalog import DONKI_ENDPOINTS

__all__ = ['ArrivalSourceReceipt', 'DonkiEndpoint', 'EnlilArrivalInput', 'EventInputs', 'SolarWindEvent', 'SourcePoll']

DonkiEndpoint = Literal[*DONKI_ENDPOINTS]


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
