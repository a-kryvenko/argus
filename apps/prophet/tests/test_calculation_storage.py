"""Calculation and byte storage preserve the published artifact representation."""
import gzip
import hashlib
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import pytest
from forecast.adapters import forecast_to_dataframe
from forecast.calculation import calculate_snapshot
from forecast.inputs import ForecastInputs
from forecast.observation import Observation, ObservationPoint
from forecast_core.inference.geomagnetic.dst.lightgbm import (
    LightgbmDstQuantileFS as DstFS,
)
from prophet.config import ProphetConfig
from prophet.exceptions import ConfigurationException
from prophet.schemas.forecast_release import ForecastArtifact
from prophet.schemas.forecast_status import ForecastPublication
from prophet.services.generation import calculation as generation
from prophet.services.generation import cycle
from prophet.services.generation.models import load_model
from prophet.services.releases import recording as ledger

ISSUE = datetime(2026, 9, 18, 12, tzinfo=UTC)


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.full(len(frame), self.value)


@pytest.fixture
def calculation_setup(tmp_path, monkeypatch):
    bundle = {'format': 'argus-revalidated-quantile-v1', 'target': 'dst',
              'lead_hours': 2, 'buckets': [(1, 2)], 'feature_columns': ['v', 'lead_hours'],
              'models': {}, 'offsets': np.zeros((2, 3)),
              'heads': [{'lo': 1, 'hi': 2, 'models': [ConstantModel(v) for v in (-20., -10., 0.)]}]}
    path = tmp_path / 'data/models/dst.joblib'
    path.parent.mkdir(parents=True)
    joblib.dump(bundle, path)
    # No forecast output path is required to calculate or store a forecast.
    config = SimpleNamespace(workdir=tmp_path, models_registry={'models': {'dst_quantile': {'model': 'dst'}}})
    points = [ObservationPoint(issue_time=ISSUE - timedelta(hours=8-i),
                               bx=1, by=2, bz=-3, v=420, n=5, t=100000,
                               kp=2, dst=-10, ap=5, f10_7=120) for i in range(8)]
    inputs = ForecastInputs(as_of=ISSUE, read_at=ISSUE, observations=Observation(points=points))
    return config, path, inputs, bundle


def install_cycle(monkeypatch, config, inputs):
    """Run a real calculation process with recorded storage calls."""
    from common import config as common_config

    recorder = Mock(run_id='run', product='dst', snapshot=AsyncMock(), store=AsyncMock(), finish=AsyncMock(
        return_value=ForecastPublication(status='published', release_id=uuid4())))
    monkeypatch.setattr(common_config, 'get_config', lambda: config)
    monkeypatch.setattr(cycle, 'load_config', ProphetConfig)
    monkeypatch.setattr(cycle, 'provenance', lambda _: {})
    monkeypatch.setattr(cycle, 'generation_lock', nullcontext)
    monkeypatch.setattr(cycle, 'RunRecorder', SimpleNamespace(begin=AsyncMock(return_value=recorder)))
    monkeypatch.setattr(cycle, 'load_product_inputs', AsyncMock(return_value=inputs))
    return recorder


async def test_loaded_model_and_pure_calculation_match_previous_csv(calculation_setup, tmp_path, monkeypatch):
    config, path, inputs, bundle = calculation_setup
    service, metadata = load_model(DstFS, workdir=config.workdir, registry=config.models_registry['models'])
    assert metadata == {'registry_name': 'dst_quantile', 'model': 'dst',
                        'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    result = calculate_snapshot(service, inputs, issue_time=ISSUE, model_info=metadata)
    expected = forecast_to_dataframe(DstFS(bundle).forecast(inputs.observations, issue_time=ISSUE))
    pd.testing.assert_frame_equal(result.frame, expected)
    assert result.frame.dst_q50.tolist() == [-10., -10.]
    assert result.model_info == metadata and result.name == 'dst_quantile'
    assert not (tmp_path / 'data/forecast').exists()

    # Reference serialization used before this refactor: DataFrame -> file -> bytes.
    reference = tmp_path / 'reference.csv'
    expected.to_csv(reference, index=False)
    recorder = install_cycle(monkeypatch, config, inputs)
    await cycle.generate('dst')
    recorder.finish.assert_awaited_once_with()
    name, content, info, rows, columns = recorder.store.call_args.args
    assert content == reference.read_bytes()
    assert info == metadata
    artifact = ForecastArtifact(name=name, csv_text=content.decode('utf-8'),
                                sha256=hashlib.sha256(content).hexdigest(),
                                row_count=rows, columns=columns, model_info=info)
    assert artifact.issue_time() == ISSUE
    assert not (tmp_path / 'data/forecast').exists()


async def test_storage_failure_stops_run_without_touching_live_exports(calculation_setup, tmp_path, monkeypatch):
    config, _, inputs, _ = calculation_setup
    live = tmp_path / 'data/forecast/dst.csv'
    live.parent.mkdir()
    live.write_bytes(b'previous release')
    recorder = install_cycle(monkeypatch, config, inputs)
    failure = RuntimeError('database unavailable')
    recorder.store.side_effect = failure
    with pytest.raises(cycle.GenerationFailed, match='database unavailable'):
        await cycle.generate('dst')
    recorder.finish.assert_awaited_once_with(error=failure)
    assert live.read_bytes() == b'previous release'
    assert list(live.parent.iterdir()) == [live]


@pytest.mark.parametrize('registry', [{}, {'dst_quantile': {'model': 'missing'}}])
def test_model_configuration_errors_are_explicit(tmp_path, registry):
    with pytest.raises(ConfigurationException):
        load_model(DstFS, workdir=tmp_path, registry=registry)


async def test_recorder_stores_exact_bytes_without_files(monkeypatch):
    pytest.importorskip('psycopg')
    columns = ['issue_time', 'valid_time', 'lead_hours', 'dst_q10', 'dst_q50', 'dst_q90']
    content = (','.join(columns) + '\n2026-09-18T12:00:00Z,2026-09-18T13:00:00Z,1,1,2,3\n').encode()
    connection = Mock(execute=AsyncMock(return_value=Mock()))
    connect = Mock(return_value=nullcontext(connection))
    monkeypatch.setattr(ledger, 'transaction', connect)
    upload = Mock(return_value='forecast.csv.gz')
    monkeypatch.setattr(ledger, 'create_artifact_object', upload)
    recorder = ledger.RunRecorder('run-id', connection, product='dst')
    await recorder.store('dst_quantile', content, {'sha256': 'model-hash'}, 1, columns)
    connect.assert_called_once_with(connection)
    values = connection.execute.call_args.args[1]
    assert (values['run_id'], values['name']) == ('run-id', 'dst_quantile')
    assert values['object_key'] == 'forecast.csv.gz'
    assert upload.call_args.args[:3] == ('dst', 'run-id', 'dst_quantile')
    assert gzip.decompress(upload.call_args.args[3]) == content
    assert values['sha256'] == hashlib.sha256(content).hexdigest()
    assert values['row_count'] == 1
    assert values['columns'] == columns
    assert values['issue_time'] == ISSUE
    assert values['model_info'] == {'sha256': 'model-hash'}


async def test_empty_result_is_rejected_before_database_access(monkeypatch):
    connection = Mock(execute=AsyncMock(return_value=Mock()))
    connect = Mock()
    monkeypatch.setattr(ledger, 'transaction', connect)
    with pytest.raises(ValueError, match='empty forecast'):
        await ledger.RunRecorder('run-id', connection, product='dst').store('test', b'value\n', {}, 0, ['value'])
    connect.assert_not_called()


def test_density_returns_same_grid_and_serialization_without_storage(monkeypatch, tmp_path):
    from importlib import import_module

    from common import config
    density_forecast = import_module("forecast_core.models.AtmosphericDensityForecastService")
    from forecast.calculation import calculate_snapshot
    from forecast_core.models.AtmosphericDensityForecastService import (
        AtmosphericDensityForecastService,
    )

    drivers = pd.DataFrame([{
        'valid_time': ISSUE + timedelta(hours=lead), 'observed_at': ISSUE,
        'f10_7': 140., 's10': 115., 'm10': 120., 'y10': 135.,
        'f10_7_81mean': 125., 's10_81mean': 110., 'm10_81mean': 105., 'y10_81mean': 112.,
        'dtc': 80., 'background_method': 'trailing_81_daily_values',
        'background_interpolated_days': 0, 'dtc_method': 'test',
        'history_start': ISSUE - timedelta(days=81), 'dtc_observed_at': ISSUE,
    } for lead in (0, 1)])
    grid = drivers.assign(
        driver_mode='observed_persistence', altitude_km=400., latitude_deg=0.,
        rho_kg_m3=[1.5e-12, 2.5e-12], rho_lon_p10_kg_m3=[1.1e-12, 2.1e-12],
        rho_lon_p90_kg_m3=[1.9e-12, 2.9e-12],
    )
    expected = grid.copy()
    expected.insert(0, 'issue_time', ISSUE)
    expected.insert(2, 'lead_hours', [0, 1])
    monkeypatch.setattr(config, 'get_config', lambda: pytest.fail('Calculation must not load configuration'))
    monkeypatch.setattr(density_forecast.ObservedPersistenceDrivers, 'prepare', lambda *args: drivers)
    monkeypatch.setattr(AtmosphericDensityForecastService, 'forecast_grid', lambda *args, **kwargs: grid.copy())
    monkeypatch.chdir(tmp_path)
    inputs = ForecastInputs(as_of=ISSUE, read_at=ISSUE, observations=Observation(points=[]))
    result = calculate_snapshot(AtmosphericDensityForecastService(density_model='DTM2020'), inputs, issue_time=ISSUE,
        model_info={'backend': 'forecast_core', 'registry_name': 'atmospheric_density', 'issue_time': ISSUE.isoformat()})
    pd.testing.assert_frame_equal(result.frame, expected)
    assert list(tmp_path.iterdir()) == []
    assert result.model_info == {'backend': 'forecast_core', 'registry_name': 'atmospheric_density',
                                 'issue_time': ISSUE.isoformat()}
    reference = tmp_path / 'reference.csv'
    expected.to_csv(reference, index=False)
    serialized = generation.serialize(result)
    name, content, info, rows, columns = (serialized.name, serialized.content, serialized.model_info,
                                        serialized.row_count, serialized.columns)
    assert content == reference.read_bytes()
    assert rows == 2 and columns == list(expected.columns)
    artifact = ForecastArtifact(name=name, csv_text=content.decode('utf-8'),
                                sha256=hashlib.sha256(content).hexdigest(),
                                row_count=rows, columns=columns, model_info=info)
    assert artifact.issue_time() == ISSUE


@pytest.mark.parametrize('model', ['DTM2020', 'JB2008'])
def test_density_generation_passes_registry_and_records_actual_model(tmp_path, monkeypatch, model):
    from forecast_core.models.AtmosphericDensityForecastService import (
        AtmosphericDensityForecastService,
    )
    inputs = ForecastInputs(as_of=ISSUE, read_at=ISSUE, observations=Observation(points=[]))
    registry = {'atmospheric_density': {'model': model, 'runtime_path': 'data/models/licensed-dtm'}}
    def snapshot(service, inputs, *, issue_time):
        assert service.density_model == model
        assert service.runtime_path == tmp_path/'data/models/licensed-dtm'
        return pd.DataFrame({'issue_time': [issue_time], 'valid_time': [issue_time], 'lead_hours': [0],
            'rho_kg_m3': [1e-12]})
    monkeypatch.setattr(AtmosphericDensityForecastService, 'forecast_snapshot', snapshot)
    artifacts = generation.calculate_product(generation.CalculationRequest('atmospheric-density', inputs, tmp_path, registry))
    assert artifacts[0].model_info['density_model'] == model
    assert artifacts[0].model_info['driver_mode'] == 'observed_persistence'


pytestmark = pytest.mark.anyio
