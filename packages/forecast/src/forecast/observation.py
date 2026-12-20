from datetime import datetime
from math import floor, isfinite

from pydantic import BaseModel, ConfigDict, field_validator


class ObservationPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_time: datetime
    bx: float
    by: float
    bz: float
    v: float
    n: float
    t: float
    kp: int
    dst: int
    ap: int
    f10_7: int
    # Provisional GOES-derived daily estimates sampled at the observation hour.
    s10: float | None = None
    m10: float | None = None
    y10: float | None = None

    @field_validator('kp', 'dst', 'ap', 'f10_7', mode='before')
    @classmethod
    def round_model_input(cls, value: object) -> object:
        """Round model inputs to the nearest integer, with halves away from zero."""
        if not isinstance(value, float) or not isfinite(value):
            return value
        magnitude = floor(abs(value) + 0.5)
        return -magnitude if value < 0 else magnitude


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    points: list[ObservationPoint]
