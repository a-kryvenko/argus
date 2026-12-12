"""Validate configured collection sources against the Clio product registry."""
from clio_contracts.clio_config import ClioObservations as ProjectObservations
from clio_contracts.clio_config import ObservationPolicy, SolarWindEvents
from pydantic import model_validator

from clio.ingestion.utils.products import OBSERVATIONS, PRODUCTS

__all__ = ['ClioObservations', 'ObservationPolicy', 'SolarWindEvents', 'load_observation_config']


class ClioObservations(ProjectObservations):
    @model_validator(mode='after')
    def compatible_products(self):
        for metric, policy in self.observations.items():
            if metric not in OBSERVATIONS:
                raise ValueError(f'{metric}: unknown observation; supported: {", ".join(OBSERVATIONS)}')
            definition = OBSERVATIONS[metric]
            if definition.kind == 'file' and policy.retention_days is None:
                raise ValueError(f'{metric}: retention_days is required')
            if definition.kind == 'numeric' and policy.retention_days is not None:
                minimum = max(self.retention.live_days, policy.backfill_days)
                if policy.retention_days < minimum:
                    raise ValueError(f'{metric}: retention_days must cover the {minimum}-day numeric window')
            for mode in ('live', 'historical'):
                sources = getattr(policy.sources, mode)
                for name in sources:
                    product = PRODUCTS.get(name)
                    if (product is None or metric not in product.metrics or mode not in product.modes
                            or product.kind != OBSERVATIONS[metric].kind):
                        raise ValueError(f'{metric}: incompatible or unknown {mode} product {name}')
                    # Live numeric slots group samples by their original timestamps.
                    if mode == 'live' and product.kind == 'numeric':
                        continue
                    resolution = policy.live_resolution_minutes if mode == 'live' else policy.resolution_minutes
                    if product.slot_minutes and resolution % product.slot_minutes:
                        raise ValueError(f'{metric}: {mode} resolution must be a multiple of {product.slot_minutes} minutes for {name}')
        return self

def load_observation_config() -> ClioObservations:
    from common.config import get_config

    config = get_config().project_config
    return ClioObservations.model_validate(config.get('clio', {'observations': {}}))
