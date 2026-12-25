"""Calculate one product and return its exact serialized artifact bytes."""
import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from forecast.inputs import ForecastInputs

from prophet.schemas.forecast_release import MAX_ARTIFACT_BYTES
from prophet.services.generation.products import PRODUCTS, Model


@dataclass(frozen=True)
class CalculationRequest:
    """Serializable input for a child process; never carries a database writer."""

    product: str
    inputs: ForecastInputs
    workdir: Path
    registry: dict


@dataclass(frozen=True)
class Artifact:
    name: str
    content: bytes
    model_info: dict
    row_count: int
    columns: list[str]


def serialize(result):
    return Artifact(result.name, result.frame.to_csv(index=False).encode('utf-8'),
                    result.model_info, len(result.frame), list(result.frame.columns))


def proswin_metadata(product, inputs, metadata):
    details = {
        'proswin_input_records': len(inputs.proswin_predictions),
        'input_cutoff': inputs.as_of.isoformat(),
        'proswin_ready_at': inputs.proswin_ready_at.isoformat() if inputs.proswin_ready_at else None,
        'proswin_job': {key: value for key, value in inputs.proswin_job.items() if key != 'predictions'},
    }
    if product == 'solar-wind-speed':
        from forecast_core.inference.plasma.speed.dlinear_proswin import (
            KNOTS,
            VERSION,
            WEIGHTS,
        )
        from forecast_core.models.proswin import CHECKPOINT_SHA
        identity = {'base_bundle_sha256': metadata['sha256'], 'version': VERSION,
                    'proswin_checkpoint_sha256': CHECKPOINT_SHA, 'knots': KNOTS, 'weights': WEIGHTS}
        details.update(identity, sha256=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                       model=VERSION, speed_point_model=VERSION,
                       uncertainty='DLinear empirical offsets; blend calibration pending')
    elif product == 'solar-wind-temperature':
        speed_input = ' and PROSWIN speed' if inputs.proswin_predictions else ''
        details.update(temperature_point_model='LightGBM with T/n/v history' + speed_input,
                       uncertainty='Per-head NRT 2025 residual q10/q90')
    return details


def _load_service(model: Model, request: CalculationRequest, issue_time: datetime):
    if model.bundled:
        from prophet.services.generation.models import load_model
        return load_model(model.service_class(), workdir=request.workdir, registry=request.registry)
    # Atmospheric density uses an external runtime instead of a trained bundle.
    entry = request.registry[model.artifact]
    service = model.service_class()(
        density_model=entry.get('model', 'JB2008'),
        runtime_path=request.workdir / entry.get('runtime_path', 'data/models/dtm2020'))
    return service, {'backend': 'forecast_core', 'registry_name': service.registry_name,
                     'issue_time': issue_time.isoformat()}


def _run_model(model: Model, service, metadata: dict, request: CalculationRequest, issue_time: datetime):
    from forecast.calculation import ForecastResult, calculate_snapshot
    if model.outputs:
        frames = service.forecast_snapshot(request.inputs, issue_time=issue_time)
        if set(frames) != set(model.outputs):
            raise ValueError(f'Unexpected output artifacts for {model.artifact}')
        return [ForecastResult(name, frames[name], metadata) for name in model.outputs]
    result = calculate_snapshot(service, request.inputs, issue_time=issue_time, model_info=metadata)
    if result.name != model.artifact:
        raise ValueError(f'Expected artifact {model.artifact}, received {result.name}')
    if model.run_details:
        result.model_info.update(getattr(service, model.run_details))
    return [result]


def _serialize_product(results) -> list[Artifact]:
    artifacts = [serialize(result) for result in results]
    if any(len(artifact.content) > MAX_ARTIFACT_BYTES for artifact in artifacts):
        raise ValueError('Forecast artifact exceeds 32 MiB')
    if sum(len(artifact.content) for artifact in artifacts) > 2 * MAX_ARTIFACT_BYTES:
        raise ValueError('Forecast product exceeds 64 MiB')
    return artifacts


def calculate_product(request: CalculationRequest) -> list[Artifact]:
    """Child entry point: only model files are read; no configuration, HTTP or DB."""
    product, inputs = request.product, request.inputs
    if product == 'solar-wind-events':
        from prophet.services.events.calculation import calculate
        from prophet.services.events.speed import calculate_speed
        return calculate(inputs, registry=request.registry,
                         speed_calculator=lambda events: calculate_speed(request, events))
    issue_time = inputs.as_of.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    spec = PRODUCTS[product]
    results, services = {}, {}
    for model in spec.models:
        if model.artifact == 'f10_7_quantile':
            from prophet.services.generation.f107 import calculate_f107
            results[model.artifact] = calculate_f107(
                inputs, issue_time=issue_time, workdir=request.workdir, registry=request.registry,
                legacy_service=model.service_class())
            continue
        service, metadata = _load_service(model, request, issue_time)
        if 'proswin_queue' in spec.optional_inputs:
            metadata.update(proswin_metadata(product, inputs, metadata))
        services[model.artifact] = service
        for result in _run_model(model, service, metadata, request, issue_time):
            results[result.name] = result
    if product == 'solar-wind-speed':
        from prophet.services.events.speed import (
            attach_speed_outlook,
            integrate_speed_forecast,
        )
        outlook = attach_speed_outlook(request, results['plasma_speed_quantile'])
        integrate_speed_forecast(request, results, services, outlook)
    return _serialize_product(results.values())


def calculate_serialized(request):
    """Share the memory budget with the optional remote-container child."""
    if request.product == 'solar-wind-events':
        return calculate_product(request)
    from prophet.services.heavy_task import heavy_task
    with heavy_task(request.workdir / 'data'):
        return calculate_product(request)
