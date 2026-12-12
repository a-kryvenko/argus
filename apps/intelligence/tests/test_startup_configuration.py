import asyncio
import os
from unittest.mock import AsyncMock, Mock

import pytest
from common import config
from intelligence import main, worker
from pydantic import ValidationError


@pytest.fixture
def invalid_project_configuration(monkeypatch, tmp_path):
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'project.yaml').write_text('[]')
    (configs / 'models_registry.yaml').write_text('{}')
    monkeypatch.setattr(config, '_config', None)
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    monkeypatch.delenv('FORECASTS_URL', raising=False)


def test_http_service_rejects_invalid_project_configuration(invalid_project_configuration):
    async def start():
        async with main.app.router.lifespan_context(main.app):
            pytest.fail('HTTP service started with invalid configuration')

    with pytest.raises(ValidationError, match='valid dictionary'):
        asyncio.run(start())


def test_worker_rejects_invalid_project_configuration(invalid_project_configuration, monkeypatch, tmp_path):
    scheduler = Mock(side_effect=AssertionError('worker started with invalid configuration'))
    monkeypatch.setattr(worker, 'WorkerScheduler', scheduler)
    heartbeat = tmp_path / 'worker-state.json'
    with pytest.raises(ValidationError, match='valid dictionary'):
        worker.worker(heartbeat_file=heartbeat)
    assert not heartbeat.exists()


@pytest.mark.parametrize('startup', ['http', 'worker'])
def test_startup_preserves_process_service_credentials(startup, monkeypatch, tmp_path):
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'project.yaml').write_text('{}')
    (configs / 'models_registry.yaml').write_text('{}')
    (tmp_path / '.env.local').write_text('INTELLIGENCE_SERVICE_TOKEN=local-dotenv')
    monkeypatch.setattr(config, '_config', None)
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    monkeypatch.setenv('INTELLIGENCE_SERVICE_TOKEN', 'process-token')
    monkeypatch.delenv('FORECASTS_URL', raising=False)

    if startup == 'http':
        async def start():
            async with main.app.router.lifespan_context(main.app):
                assert os.environ['INTELLIGENCE_SERVICE_TOKEN'] == 'process-token'

        asyncio.run(start())
    else:
        scheduler = Mock(serve=AsyncMock())
        monkeypatch.setattr(worker, 'WorkerScheduler', Mock(return_value=scheduler))
        worker.worker()
        scheduler.serve.assert_awaited_once()

    assert os.environ['INTELLIGENCE_SERVICE_TOKEN'] == 'process-token'
