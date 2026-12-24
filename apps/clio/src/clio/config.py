"""Clio collection and retention policies."""

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from clio.observationcatalog import METRICS, RAW_METRICS
from clio.products import OBSERVATIONS, PRODUCTS


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Sources(StrictModel):
    historical: list[str] = Field(min_length=1)

    @field_validator('historical')
    @classmethod
    def unique_products(cls, values):
        if len(values) != len(set(values)):
            raise ValueError('Source priorities must not contain duplicates')
        return values


class ObservationPolicy(StrictModel):
    """Backfill of one observation. Scouts collect live feeds without a policy."""
    sources: Sources
    backfill_days: int = Field(strict=True, gt=0)
    resolution_minutes: int = Field(strict=True, gt=0)


class SolarWindEvents(StrictModel):
    enabled: bool = False
    lookback_days: int = Field(default=30, strict=True, ge=7, le=90)


class Retention(StrictModel):
    live_days: int = Field(default=6, strict=True, gt=0)
    # Published 81-day means can lag their release by more than the live window.
    mean_days: int = Field(default=14, strict=True, gt=0)
    normalized_days: int = Field(default=60, strict=True, gt=0)


class ClioObservations(StrictModel):
    retention: Retention = Field(default_factory=Retention)
    solar_wind_events: SolarWindEvents = Field(default_factory=SolarWindEvents)
    # Prophet derives solar indices from this many days of hourly GOES means.
    goes_backfill_days: int = Field(default=0, strict=True, ge=0)
    observations: dict[str, ObservationPolicy]

    def raw_retention_days(self, metric: str) -> int:
        public_id = RAW_METRICS.get(metric, {}).get('id')
        if METRICS.get(public_id, {}).get('group') == 'model':
            return max(self.retention.live_days, self.retention.mean_days)
        return self.retention.live_days

    @model_validator(mode='after')
    def compatible_products(self):
        for metric, policy in self.observations.items():
            if metric not in OBSERVATIONS:
                raise ValueError(f'{metric}: unknown observation; supported: {", ".join(OBSERVATIONS)}')
            if OBSERVATIONS[metric].kind == 'file' and policy.backfill_days > self.retention.live_days:
                # Normalization downloads originals through raw links, which expire with live samples.
                raise ValueError(f'{metric}: file backfill_days must not exceed retention.live_days')
            for name in policy.sources.historical:
                product = PRODUCTS.get(name)
                if product is None or metric not in product.metrics:
                    raise ValueError(f'{metric}: incompatible or unknown historical product {name}')
                if product.slot_minutes and policy.resolution_minutes % product.slot_minutes:
                    raise ValueError(f'{metric}: historical resolution must be a multiple of {product.slot_minutes} minutes for {name}')
        return self


def load_observation_config() -> ClioObservations:
    from common.config import get_config

    config = get_config().project_config
    return ClioObservations.model_validate(config.get('clio', {'observations': {}}))
