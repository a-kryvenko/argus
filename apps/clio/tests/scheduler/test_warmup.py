import asyncio
import json
import signal
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger
from clio.report import JobReport
from clio.scheduler import warmup, worker
from common import scheduler as shared_scheduler


@pytest.fixture
def state_path(tmp_path):
    return tmp_path / "worker-state.json"


def test_worker_requires_heartbeat_file(monkeypatch):
    setup = Mock()
    monkeypatch.setattr(worker, "setup_sentry", setup)
    with pytest.raises(SystemExit) as caught:
        worker.entrypoint([])
    assert caught.value.code == 2
    setup.assert_not_called()


def test_worker_passes_heartbeat_file_to_main(monkeypatch, tmp_path):
    path = tmp_path / "custom state.json"
    main = AsyncMock()
    monkeypatch.setattr(worker, "main", main)
    monkeypatch.setattr(worker, "setup_sentry", Mock())
    monkeypatch.setattr(worker.sentry_sdk, "flush", Mock())
    worker.entrypoint(["--heartbeat-file", str(path)])
    main.assert_awaited_once_with(path)


@pytest.mark.parametrize("seconds,pending,expected", [
    (10, False, False),
    (60, False, False),
    (61, False, True),
    (10, True, True),
])
def test_warmup_threshold(monkeypatch, seconds, pending, expected):
    now = datetime(2026, 10, 31, tzinfo=UTC)
    monkeypatch.setattr(warmup, "datetime", SimpleNamespace(
        now=lambda tz: now, fromisoformat=datetime.fromisoformat,
    ))
    previous = {
        "last_checked_at": (now - timedelta(seconds=seconds)).isoformat(),
        "warmup_pending": pending,
    }
    assert warmup.needs_warmup(previous) is expected
    assert warmup.needs_warmup(None)


def test_cold_start_collects_while_archive_is_blocked(monkeypatch, state_path):
    async def check():
        collecting = asyncio.Event()
        backfilling = asyncio.Event()
        release = asyncio.Event()
        signals = {}

        async def backfill(config, *, now):
            assert shared_scheduler.ready(state_path, require_started=True)
            backfilling.set()
            await release.wait()
            return JobReport()

        async def collect(stop):
            collecting.set()
            await stop.wait()

        normalize = AsyncMock(return_value=JobReport())
        monkeypatch.setattr("clio.backfill.main.backfill", backfill)
        monkeypatch.setattr("clio.scheduler.jobs.run_normalize", normalize)
        monkeypatch.setattr(worker, "run_ouroboros", collect)
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "add_signal_handler", lambda sig, callback: signals.update({sig: callback}))

        task = asyncio.create_task(worker.main(state_path))
        await asyncio.wait_for(asyncio.gather(collecting.wait(), backfilling.wait()), timeout=2)
        assert warmup.read_state(state_path)["warmup_pending"]
        normalize.assert_not_awaited()
        signals[signal.SIGTERM]()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        await asyncio.wait_for(task, timeout=2)
        normalize.assert_awaited_once()
        assert not shared_scheduler.ready(state_path, require_started=True)
        assert not warmup.read_state(state_path)["warmup_pending"]

    asyncio.run(check())


@pytest.mark.parametrize("required", [True, False])
def test_recurring_jobs(required):
    scheduler = AsyncIOScheduler(timezone=UTC)
    worker.configure_jobs(scheduler, warmup_required=required)
    jobs = {job.id: job for job in scheduler.get_jobs()}
    if required:
        assert isinstance(jobs.pop("warmup").trigger, DateTrigger)
    assert set(jobs) == {"file-backfill", "normalize", "cleanup"}


def test_healthcheck_rejects_recent_heartbeat_before_scheduler_started(state_path):
    assert not shared_scheduler.ready(state_path, require_started=True)
    shared_scheduler.write_heartbeat(state_path, {"scheduler_started": False})
    assert not shared_scheduler.ready(state_path, require_started=True)
    shared_scheduler.write_heartbeat(state_path, {"scheduler_started": True})
    assert shared_scheduler.ready(state_path, require_started=True)


def test_heartbeat_updates_timestamp_and_preserves_pending(state_path):
    old_timestamp = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    state = {"last_checked_at": old_timestamp, "warmup_pending": True}
    state_path.write_text(json.dumps(state))

    shared_scheduler.write_heartbeat(state_path, state)
    current = warmup.read_state(state_path)
    assert current["last_checked_at"] != old_timestamp
    assert current["warmup_pending"]


def test_heartbeat_write_failure_stops_worker(monkeypatch, state_path):
    shared_scheduler.write_heartbeat(state_path, {"warmup_pending": False})

    def broken_heartbeat(path, state):
        raise OSError("heartbeat write failed")

    monkeypatch.setattr(shared_scheduler, "write_heartbeat", broken_heartbeat)

    async def check():
        monkeypatch.setattr(asyncio.get_running_loop(), "add_signal_handler", lambda *args: None)
        with pytest.raises(ExceptionGroup) as error:
            await asyncio.wait_for(worker.main(state_path), timeout=2)
        assert isinstance(error.value.exceptions[0], OSError)
        assert str(error.value.exceptions[0]) == "heartbeat write failed"
        assert len(asyncio.all_tasks()) == 1

    asyncio.run(check())
