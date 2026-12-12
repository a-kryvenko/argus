"""Fixtures and release builders for Prophet storage tests."""
import csv
import os
from datetime import datetime, timedelta
from io import StringIO
from types import SimpleNamespace

import boto3
import pytest
from botocore.config import Config
from common import config as common_config
from common.data import datamanager

from tests.support.database import database, migrate

__all__ = ['database']


@pytest.fixture
def recorder_database(database, monkeypatch, tmp_path):
    dsn, passwords, environment = database
    migrate(environment)
    monkeypatch.delenv('PROPHET_ARTIFACT_STORAGE', raising=False)
    for key, value in environment.items():
        if key.startswith('PROPHET_DB_'):
            monkeypatch.setenv(key, value)
    return dsn, passwords, SimpleNamespace(workdir=tmp_path, models_registry={})


@pytest.fixture
async def recorder_setup(recorder_database):
    from prophet.db.locks import generation_lock
    async with generation_lock() as writer:
        yield (*recorder_database, writer)


@pytest.fixture
def forecast_s3(monkeypatch):
    endpoint = os.getenv('TEST_FORECAST_S3_ENDPOINT')
    if not endpoint:
        pytest.skip('TEST_FORECAST_S3_ENDPOINT must point to a disposable SeaweedFS server')
    monkeypatch.setenv('S3_ENDPOINT_URL', endpoint)
    monkeypatch.setenv('S3_REGION', 'us-east-1')
    monkeypatch.setenv('S3_ACCESS_KEY_ID', 'argus-dev-reader')
    monkeypatch.setenv('S3_SECRET_ACCESS_KEY', 'argus-dev-reader-secret')
    monkeypatch.setattr(common_config, '_config', None)
    monkeypatch.setattr(datamanager, 's3_client', None)
    client = boto3.client(
        's3', endpoint_url=endpoint, region_name='us-east-1',
        aws_access_key_id='argus-dev-writer', aws_secret_access_key='argus-dev-writer-secret',
        config=Config(s3={'addressing_style': 'path'}),
    )
    try:
        yield client
    finally:
        client.close()
        if datamanager.s3_client is not None:
            datamanager.s3_client.close()


async def store_density(run, issue: datetime) -> None:
    rows = [{'issue_time': issue.isoformat(), 'valid_time': (issue + timedelta(hours=lead)).isoformat(),
             'lead_hours': lead, 'observed_at': (issue - timedelta(days=5)).isoformat(),
             'driver_mode': 'observed_persistence', 'background_method': 'trailing_81_daily_values',
             'dtc_method': 'causal_dst_ap_v1', 'history_start': (issue - timedelta(days=85)).isoformat(),
             'dtc_observed_at': issue.isoformat(), 'altitude_km': 400, 'latitude_deg': 0,
             'rho_kg_m3': 1e-12, 'rho_lon_p10_kg_m3': 8e-13, 'rho_lon_p90_kg_m3': 2e-12}
            for lead in range(49)]
    columns = list(rows[0])
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    await run.store('atmospheric_density', stream.getvalue().encode(), {}, len(rows), columns)


def product_artifacts(names=('dst_quantile',), issue='2026-09-13T00:00:00+00:00'):
    from common.schemas.forecast_release import PREDICTION_COLUMNS
    from prophet.services.generation.calculation import Artifact
    valid = (datetime.fromisoformat(issue) + timedelta(hours=1)).isoformat()
    for name in names:
        if name == 'solar_wind_events':
            from pathlib import Path

            from clio_contracts.observation import Observation
            from clio_contracts.solar_wind_events import EventInputs
            from forecast.inputs import ForecastInputs
            from prophet.services.generation.calculation import (
                CalculationRequest,
                calculate_product,
            )
            time = datetime.fromisoformat(issue)
            inputs = ForecastInputs(as_of=time, read_at=time, observations=Observation(points=[]),
                                    solar_wind_events=EventInputs(read_at=time))
            artifact = calculate_product(CalculationRequest('solar-wind-events', inputs, Path('/unused'), {}))[0]
            yield artifact
            content = artifact.content.decode()
            continue
        columns = ['issue_time', 'valid_time', 'lead_hours', *PREDICTION_COLUMNS[name]]
        values = [issue, valid, '1', *('0' for _ in PREDICTION_COLUMNS[name])]
        content = ','.join(columns) + '\n' + ','.join(values) + '\n'
        yield Artifact(name, content.encode('utf-8'), {}, 1, columns)





async def store_product(run, names=('dst_quantile',), issue='2026-09-13T00:00:00+00:00'):
    for artifact in product_artifacts(names, issue):
        await run.store(artifact.name, artifact.content, artifact.model_info, artifact.row_count, artifact.columns)
    return artifact.content.decode('utf-8')
