"""Expected status response of the Prophet HTTP API."""
from typing import Literal
from uuid import UUID

from prophet.schemas.forecast_status import ForecastPublication
from pydantic import AwareDatetime, BaseModel


class CurrentReleaseStatus(BaseModel):
    release_id: UUID
    run_id: UUID
    issue_time: AwareDatetime
    published_at: AwareDatetime
    started_at: AwareDatetime
    input_diagnostics: dict | None


class ForecastAttemptStatus(BaseModel):
    run_id: UUID
    status: Literal['running', 'succeeded', 'partial', 'failed', 'interrupted']
    started_at: AwareDatetime
    finished_at: AwareDatetime | None
    error: str | None
    input_diagnostics: dict | None
    publication: ForecastPublication | None


class AttemptArtifactStatus(BaseModel):
    name: str
    status: Literal['stored', 'skipped']
    error: str | None


class ForecastStatus(BaseModel):
    contract_version: Literal[1]
    product: str
    assessed_at: AwareDatetime
    mode: Literal['observe']
    current_release: CurrentReleaseStatus | None
    release_age_hours: float | None
    existing_public_max_age_hours: float | None
    freshness: Literal['unavailable', 'future_issue_time', 'unconfigured', 'stale', 'within_age_limit']
    latest_attempt: ForecastAttemptStatus | None
    latest_attempt_artifacts: list[AttemptArtifactStatus]
    note: str


class ForecastsStatus(BaseModel):
    contract_version: Literal[1]
    products: list[ForecastStatus]
