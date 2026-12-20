"""Dashboard request validation for spacecraft drag monitoring."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DragModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class DragThresholds(DragModel):
    elevated_altitude_loss_m: float = Field(gt=0)
    high_altitude_loss_m: float = Field(gt=0)

    @model_validator(mode='after')
    def ordered(self):
        if self.high_altitude_loss_m <= self.elevated_altitude_loss_m:
            raise ValueError('High threshold must exceed elevated threshold')
        return self


class AttitudeMode(DragModel):
    name: str = Field(min_length=1, max_length=80, pattern=r'\S')
    effective_area_m2: float = Field(gt=0, le=1e6)
    drag_coefficient: float = Field(gt=0, le=10)


class DragEventPolicy(DragModel):
    growth_percent: float = Field(gt=0, le=10000)
    growth_min_m: float = Field(gt=0)


class DragProfileInput(DragModel):
    name: str = Field(min_length=1, max_length=120, pattern=r'\S')
    altitude_km: float = Field(ge=200, le=800)
    inclination_deg: float = Field(ge=0, le=180)
    mass_kg: float = Field(ge=0.01, le=1e7)
    horizon_hours: Literal[24, 48] = 24
    thresholds: DragThresholds
    modes: list[AttitudeMode] = Field(min_length=1, max_length=5)
    active_mode: str = Field(min_length=1, max_length=80)
    enabled: bool = True
    event_policy: DragEventPolicy | None = None

    @model_validator(mode='after')
    def valid_modes(self):
        names = [mode.name for mode in self.modes]
        if len(set(names)) != len(names) or self.active_mode not in names:
            raise ValueError('Mode names must be unique and include the active mode')
        return self
