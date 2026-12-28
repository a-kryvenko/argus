"""Filesystem request/reply queue. The idle consumer imports no model libraries."""
import fcntl
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from prophet.services.files import atomic_write
from prophet.services.proswin.cache import cache_root

logger = logging.getLogger(__name__)
TIMEOUT = 240
JOB_RETENTION_SECONDS = 2 * 86400


def prepare(inputs, timeout=TIMEOUT):
    """Freeze inputs, request inference and accept only this job's reply."""
    job = cache_root() / 'jobs' / uuid.uuid4().hex
    job.mkdir(parents=True)
    deadline = datetime.now(UTC) + timedelta(seconds=timeout)
    source = inputs.model_dump(mode='json', exclude={
        'proswin_predictions', 'proswin_ready_at', 'proswin_job',
        'solar_wind_events', 'coronal_holes', 'coronal_track', 'hss_input_status'})
    source.update(observations={'points': []}, files=[], measurements=[],
                  solar_wind_hourly=None, density_observations=[])
    atomic_write(job / 'inputs.json', json.dumps(source).encode())

    def cancel_and_terminate(signum, _frame):
        # Default termination skips finally, leaving the job running until its deadline.
        atomic_write(job / 'cancelled', b'')
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    previous = signal.signal(signal.SIGTERM, cancel_and_terminate)
    try:
        atomic_write(job / 'request.json', json.dumps({'deadline': deadline.isoformat()}).encode())
        while datetime.now(UTC) < deadline + timedelta(seconds=5):
            if (job / 'result.json').exists():
                result = json.loads((job / 'result.json').read_text())
                inputs.proswin_job = {'id': job.name, **{k: v for k, v in result.items() if k != 'predictions'}}
                if result['status'] == 'succeeded':
                    from forecast.inputs import ProswinPrediction
                    inputs.proswin_predictions = [ProswinPrediction.model_validate(r) for r in result['predictions']]
                    inputs.proswin_ready_at = datetime.fromisoformat(result['finished_at'])
                return inputs
            time.sleep(.25)
        inputs.proswin_job = {'id': job.name, 'status': 'timeout'}
        logger.warning('PROSWIN request timed out; using pre-existing causal cache / DLinear')
        return inputs
    finally:
        atomic_write(job / 'cancelled', b'')
        signal.signal(signal.SIGTERM, previous)


def reply(job: Path, status: str, predictions: list | None = None) -> None:
    atomic_write(job / 'result.json', json.dumps({
        'status': status, 'finished_at': datetime.now(UTC).isoformat(), 'predictions': predictions or [],
    }).encode())


def run_job(job: Path) -> None:
    deadline = datetime.fromisoformat(json.loads((job / 'request.json').read_text())['deadline'])

    def expired():
        return (job / 'cancelled').exists() or datetime.now(UTC) >= deadline

    if expired():
        reply(job, 'expired')
        return
    logger.info('PROSWIN job %s starting', job.name)
    process = subprocess.Popen([sys.executable, '-m', 'prophet.services.proswin.worker', '--job', str(job)],
                               start_new_session=True)
    status = 'failed'
    try:
        while process.poll() is None:
            if expired():
                status = 'timeout'
                break
            time.sleep(.2)
        else:
            status = 'succeeded' if process.returncode == 0 else 'failed'
    finally:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()  # Publish completion only after the neural process is gone.
    reply(job, status, json.loads((job / 'predictions.json').read_text()) if status == 'succeeded' else None)
    logger.info('PROSWIN job %s %s; model process exited', job.name, status)


def run_pending_jobs(root: Path) -> None:
    for request in sorted((root / 'jobs').glob('*/request.json')):
        job = request.parent
        if (job / 'result.json').exists() or (job / 'cancelled').exists():
            continue
        try:
            run_job(job)
        except Exception:
            logger.exception('PROSWIN request failed: %s', job.name)
            reply(job, 'failed')


def remove_old_jobs(root: Path) -> None:
    cutoff = time.time() - JOB_RETENTION_SECONDS
    for request in (root / 'jobs').glob('*/request.json'):
        if request.stat().st_mtime < cutoff:
            shutil.rmtree(request.parent)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            run_pending_jobs(root)
            remove_old_jobs(root)
            time.sleep(.5)


if __name__ == '__main__':
    main()
