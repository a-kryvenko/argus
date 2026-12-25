import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from common import config
from common.scheduler import WorkerScheduler
from prophet import scheduler
from prophet.config import ProphetConfig
from pydantic import ValidationError


def test_repository_project_configuration_matches_prophet_schema():
    path = Path(__file__).resolve().parents[3] / 'configs/project.yaml'
    project = config.load_project_config(path)
    ProphetConfig.model_validate(project['prophet'])


def test_scheduler_rejects_invalid_prophet_config_before_starting(monkeypatch, tmp_path):
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'project.yaml').write_text('prophet: {verification_days: 0}')
    (configs / 'models_registry.yaml').write_text('models: {}')
    monkeypatch.setenv('ARGUS_WORKDIR', str(tmp_path))
    monkeypatch.setattr(config, '_config', None)
    worker = Mock()
    monkeypatch.setattr(scheduler, 'WorkerScheduler', worker)

    with pytest.raises(ValidationError, match=r'verification_days'):
        asyncio.run(scheduler.main(tmp_path / 'heartbeat.json'))

    worker.assert_not_called()


def test_prophet_scheduler_preserves_products_and_cadences(monkeypatch):
    async def check():
        worker = WorkerScheduler()
        run = AsyncMock()
        fast_l1 = AsyncMock()
        monkeypatch.setattr(scheduler, 'run_command', run)
        monkeypatch.setattr(scheduler, 'update_fast_l1', fast_l1)
        scheduler.register_jobs(worker)
        jobs = {job.id: job for job in worker.scheduler.get_jobs()}
        assert set(jobs) == {'generation:solar-wind-events', 'generation:regular', 'summary', 'verification', 'verification-summary', 'cleanup', 'artifact-cleanup', 'fast-l1'}
        now = datetime(2026, 11, 24, 1, 1, tzinfo=UTC)
        fast_job = jobs.pop('fast-l1')
        assert fast_job.trigger.get_next_fire_time(None, now) == now.replace(second=20)
        await fast_job.func()
        fast_l1.assert_awaited_once_with()
        run.assert_not_called()
        for job_id, job in jobs.items():
            command, expected = {
                'generation:solar-wind-events': (('generation', 'solar-wind-events'), (1, 5)),
                'generation:regular': (('generation', 'regular'), (1, 10)),
                'summary': (('summary',), (1, 5)),
                'verification': (('verification', 'all'), (1, 30)),
                'verification-summary': (('verification-summary',), (1, 40)),
                'cleanup': (('cleanup', '--apply'), (1, 45)),
                'artifact-cleanup': (('cleanup', '--artifacts', '--apply'), (3, 52)),
            }[job_id]
            fire = job.trigger.get_next_fire_time(None, now)
            assert (fire.hour, fire.minute) == expected
            if job_id == 'verification':
                assert job.trigger.get_next_fire_time(fire, fire) == fire + timedelta(days=1)
            await job.func()
            run.assert_awaited_with(job_id, command, worker.stop)

    asyncio.run(check())


def test_slow_artifact_cleanup_does_not_queue_generation(monkeypatch):
    async def check():
        worker = WorkerScheduler()
        started = asyncio.Event()
        finish = asyncio.Event()

        async def run(job_id, command, stop):
            if job_id == 'artifact-cleanup':
                started.set()
                await finish.wait()

        command = AsyncMock(side_effect=run)
        monkeypatch.setattr(scheduler, 'run_command', command)
        scheduler.register_jobs(worker)
        cleanup = asyncio.create_task(worker.scheduler.get_job('artifact-cleanup').func())
        await started.wait()
        try:
            await asyncio.wait_for(worker.scheduler.get_job('generation:regular').func(), timeout=1)
            command.assert_awaited_with('generation:regular', ('generation', 'regular'), worker.stop)
        finally:
            finish.set()
            await cleanup

    asyncio.run(check())


def test_scheduler_skips_jobs_waiting_for_the_writer_during_shutdown(monkeypatch):
    async def check():
        worker = WorkerScheduler()
        active = asyncio.Event()

        async def run(job_id, command, stop):
            active.set()
            await stop.wait()

        command = AsyncMock(side_effect=run)
        monkeypatch.setattr(scheduler, 'run_command', command)
        scheduler.register_jobs(worker)
        first = asyncio.create_task(worker.scheduler.get_job('generation:regular').func())
        await active.wait()
        queued = asyncio.create_task(worker.scheduler.get_job('summary').func())
        await asyncio.sleep(0)
        worker.stop.set()
        await asyncio.gather(first, queued)
        command.assert_awaited_once_with('generation:regular', ('generation', 'regular'), worker.stop)

    asyncio.run(check())


@pytest.mark.parametrize('command', ['summary', 'cleanup'])
def test_shutdown_terminates_any_running_command(monkeypatch, command):
    async def check():
        create = asyncio.create_subprocess_exec

        async def sleep(*args, **kwargs):
            return await create(sys.executable, '-c', 'import time; time.sleep(30)')

        monkeypatch.setattr(scheduler.asyncio, 'create_subprocess_exec', sleep)
        stop = asyncio.Event()
        running = asyncio.create_task(scheduler.run_command(command, (command,), stop))
        await asyncio.sleep(0.2)
        stop.set()
        await asyncio.wait_for(running, timeout=5)

    asyncio.run(check())
