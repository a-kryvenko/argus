"""Operational limits; model mathematics and bundle horizons remain in backends."""
from itertools import pairwise
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    model_validator,
)


class SummarySettings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    cme_grace_hours: int = Field(default=24, ge=0, le=168)
    critical_levels: dict[str, Annotated[list[FiniteFloat], Field(min_length=1, max_length=4)]] = Field(default_factory=dict)

    @model_validator(mode='after')
    def ordered_levels(self):
        if any(not (all(a < b for a, b in pairwise(levels)) or
                    all(a > b for a, b in pairwise(levels)))
               for levels in self.critical_levels.values()):
            raise ValueError('Critical levels must strictly increase or decrease')
        return self


class ProphetConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    summary: SummarySettings = Field(default_factory=SummarySettings)
    calculation_timeout_seconds: int = Field(default=540, ge=1)
    verification_days: int = Field(default=30, ge=1)
    verification_refresh_days: int = Field(default=60, ge=1)
    verification_timeout_seconds: int = Field(default=300, ge=1, le=540)


def load_config() -> ProphetConfig:
    from common.config import get_config

    return ProphetConfig.model_validate(get_config().project_config.get('prophet', {}))
