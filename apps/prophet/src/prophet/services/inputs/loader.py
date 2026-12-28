"""Prepare and reuse each input source independently within a generation cycle."""
import asyncio
import logging
from datetime import UTC, datetime

from forecast.inputs import ForecastInputs
from forecast.observation import Observation

from prophet.execution import execute
from prophet.services.generation.products import PRODUCTS
from prophet.services.inputs.clio import clio_client
from prophet.services.inputs.donki import read_events
from prophet.services.inputs.observations import (
    apply_solar_measurements,
    normalized_hourly,
    prepare_geomagnetic_history,
    read_normalized_history,
    read_observations,
    read_published_means,
    stored_observations,
)

logger = logging.getLogger(__name__)


def read_source(source, as_of, *, inputs=None):
    """Run one source read or enrichment in a supervised child."""
    if source == 'proswin_cache':
        from prophet.services.proswin.cache import read_predictions
        return read_predictions(as_of)
    if source == 'proswin_queue':
        from prophet.services.proswin.queue import prepare
        prepared = prepare(inputs)
        return prepared.proswin_predictions, prepared.proswin_ready_at, prepared.proswin_job

    with clio_client(timeout=60 if source == 'events' else 180) as client:
        if source == 'coronal_track':
            from prophet.services.inputs.corona import read_coronal_track
            return read_coronal_track(client, as_of)
        if source == 'hourly':
            return read_observations(client, as_of)
        if source == 'normalized_hourly':
            return read_normalized_history(client, as_of)
        if source == 'published_means':
            return read_published_means(client)
        if source == 'events':
            return read_events(client)
        if source == 'goes':
            from prophet.services.inputs.solar_indices import (
                read_goes_history,
                solar_measurements,
            )
            return solar_measurements(read_goes_history(client, as_of), as_of)
    raise ValueError(f'Unknown input source: {source}')


async def load_product_inputs(product: str, as_of: datetime, cache: dict, *, timeout_seconds: float) -> ForecastInputs:
    """Assemble product inputs; successful source reads are shared through cache."""
    spec = PRODUCTS[product]
    inputs = ForecastInputs(as_of=as_of, read_at=datetime.now(UTC), observations=Observation(points=[]))
    for source in (*spec.required_inputs, *spec.optional_inputs):
        if source == 'proswin_queue' and not inputs.speed_observations:
            continue
        if source not in cache:
            try:
                options = {'inputs': inputs} if source == 'proswin_queue' else {}
                cache[source] = await asyncio.to_thread(
                    execute, read_source, source, as_of, timeout_seconds=timeout_seconds, **options,
                )
            except Exception as exc:
                if source in spec.required_inputs:
                    raise RuntimeError(f'{source} input unavailable: {exc}') from exc
                logger.warning('%s optional input %s unavailable: %s', product, source, exc)
                continue
        result = cache[source]
        if source == 'hourly':
            inputs.read_at = result.read_at
            inputs.observations = result.observations.model_copy(deep=True)
            inputs.measurements = list(result.measurements)
            inputs.speed_observations = result.speed_observations
            inputs.density_observations = result.density_observations
            if 'coronal_track' in spec.optional_inputs:
                # The speed correction reads L1 plasma one solar rotation back, beyond the 29-day window.
                inputs.solar_wind_hourly = result.solar_wind_hourly
            if spec.requires_normalized and not inputs.observations.points:
                raise RuntimeError('No stored observations available in the requested history range; check ingestion')
        elif source == 'normalized_hourly':
            inputs.read_at, rows = result
            inputs.observations = stored_observations(rows)
            if product == 'geomagnetic-activity':
                inputs.geomagnetic_history = prepare_geomagnetic_history(rows, as_of)
            else:
                inputs.solar_wind_hourly = normalized_hourly(rows)
        elif source == 'events':
            inputs.solar_wind_events = result
            if source in spec.required_inputs:
                inputs.read_at = result.read_at
        elif source == 'goes':
            apply_solar_measurements(inputs, result)
        elif source == 'published_means':
            inputs.measurements.extend(result)
        elif source == 'coronal_track':
            inputs.coronal_track = result
        elif source == 'proswin_cache':
            inputs.proswin_predictions = result
        elif source == 'proswin_queue':
            inputs.proswin_predictions, inputs.proswin_ready_at, inputs.proswin_job = result
    return inputs
