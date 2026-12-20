"""Dashboard spacecraft registration and updates."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, str_strip_whitespace=True)


class AdvisoryRatioPolicy(Contract):
    review_ratio: float = Field(default=2, gt=1, le=100)
    high_ratio: float = Field(default=4, gt=1, le=100)


class AdvisorySpacecraftInput(Contract):
    name: str = Field(min_length=1, max_length=120)
    weight_kg: float | None = Field(default=None, gt=0)
    effective_area_m2: float | None = Field(default=None, gt=0)
    apoapsis_km: float = Field(ge=90, le=2500)
    periapsis_km: float = Field(ge=90, le=2500)
    inclination_deg: float = Field(ge=0, le=180)
    trajectory: None = None
    reference: None = None
    reference_mode: Literal['prophet_background'] = 'prophet_background'
    policy: AdvisoryRatioPolicy = Field(default_factory=AdvisoryRatioPolicy)
    enabled: Literal[True] = True

    @model_validator(mode='after')
    def validate_apsides(self):
        if self.apoapsis_km < self.periapsis_km:
            raise ValueError('Apoapsis must be greater than or equal to periapsis')
        return self
