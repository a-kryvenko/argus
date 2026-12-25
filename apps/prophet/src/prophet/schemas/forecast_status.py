"""Outcome of publishing a completed run."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class ForecastPublication(BaseModel):
    status: Literal['published', 'kept_current']
    release_id: UUID | None = None
    reason: Literal['newer_run', 'newer_issue_time', 'already_published'] | None = None
