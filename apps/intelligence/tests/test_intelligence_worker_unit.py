import asyncio
import json
import signal
from unittest.mock import AsyncMock

from intelligence import worker


def test_worker_retries_and_stops_gracefully(monkeypatch, capsys, tmp_path):
    from intelligence import density_monitor, monitor
    monkeypatch.setenv('INTELLIGENCE_EXPERIMENTAL_DRAG_MONITOR', 'true')
    monkeypatch.setattr(monitor, 'refresh_profiles', AsyncMock(return_value={'profiles': 0, 'failed': 0}))
    stop = asyncio.Event()
    heartbeat = tmp_path / 'worker-state.json'
    calls = []
    original = signal.getsignal(signal.SIGTERM)
    async def refresh(*, stop):
        calls.append(stop)
        if len(calls) == 1:
            raise ValueError('secret input')
        stop.set()
        return {'profiles': 1, 'failed': 0}
    monkeypatch.setattr(density_monitor, 'refresh_profiles', refresh)
    worker.worker(interval=.01, stop=stop, heartbeat_file=heartbeat)
    assert calls == [stop, stop]
    assert monitor.refresh_profiles.await_count == 2
    assert signal.getsignal(signal.SIGTERM) == original
    assert 'last_checked_at' in json.loads(heartbeat.read_text())
    output = capsys.readouterr().out
    assert 'secret input' not in output
    failed, succeeded = [json.loads(line)['density_advisory'] for line in output.splitlines()]
    assert 'error' in failed
    assert succeeded == {'profiles': 1, 'failed': 0}
