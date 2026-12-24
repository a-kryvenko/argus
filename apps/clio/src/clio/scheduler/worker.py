import argparse
import asyncio
import logging
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import sentry_sdk
from apscheduler.events import EVENT_JOB_ERROR
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from common.runtime import setup_sentry
from common.scheduler import WorkerScheduler, write_heartbeat

from clio.ouroboros.main import serve as run_ouroboros
from clio.report import JobReport, JobStatus
from clio.scheduler import warmup
from clio.scheduler.jobs import run_cleanup, run_file_backfill, run_normalize

logger = logging.getLogger(__name__)


def configure_jobs(scheduler, *, warmup_required: bool) -> None:
    if warmup_required:
        scheduler.add_job(warmup.run, DateTrigger(timezone=UTC), id="warmup")
    # Late originals are linked before the normalization that downloads them.
    scheduler.add_job(run_file_backfill, CronTrigger(minute=50, timezone=UTC), id="file-backfill")
    scheduler.add_job(run_normalize, CronTrigger(minute=0, timezone=UTC), id="normalize")
    scheduler.add_job(run_cleanup, CronTrigger(minute=15, timezone=UTC), id="cleanup")


def on_job_finished(event):
    with sentry_sdk.isolation_scope() as scope:
        scope.set_tag("service", "clio")
        scope.set_tag("job_id", event.job_id)

        if event.code == EVENT_JOB_ERROR:
            if not isinstance(event.exception, asyncio.CancelledError):
                sentry_sdk.capture_exception(event.exception)
            return

        report = event.retval
        if not isinstance(report, JobReport):
            return
        if report.status == JobStatus.BUSY:
            logger.info("Job %s reported an existing collection in progress", event.job_id)
        if not report.failures:
            return

        targets = {failure.target for failure in report.failures}
        attempts = []
        for attempt in report.attempts:
            if targets.isdisjoint(attempt.metrics):
                continue
            record = {"product": attempt.product, "metrics": list(attempt.metrics), **attempt.details}
            if attempt.error:
                record["error"] = attempt.error.partition("\n")[0][:500]
            attempts.append(record)

        details = {
            "status": report.status,
            "failures": [asdict(failure) for failure in report.failures],
            "source_attempts": attempts,
        }
        logger.warning("Job %s completed with failures: %s", event.job_id, details)
        scope.set_context("job_result", details)
        sentry_sdk.capture_message("Scheduler job completed with failures", level="warning")


def entrypoint(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--heartbeat-file", type=Path, required=True)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    try:
        setup_sentry()
        asyncio.run(main(args.heartbeat_file))
    except Exception as exc:
        logger.exception("Scheduler worker failed")
        sentry_sdk.capture_exception(exc)
        raise SystemExit(1) from None
    finally:
        sentry_sdk.flush(timeout=2)

async def main(heartbeat_path: Path):
    required = warmup.needs_warmup(warmup.read_state(heartbeat_path))
    state = {"warmup_pending": required, "scheduler_started": False, "jobs": {}}
    write_heartbeat(heartbeat_path, state)

    def report(event):
        status = "failed" if event.code == EVENT_JOB_ERROR else "complete"
        if isinstance(event.retval, JobReport):
            status = event.retval.status
        if event.job_id == "warmup" and status in {"complete", "partial"}:
            state["warmup_pending"] = False
        state["jobs"][event.job_id] = {"status": status, "finished_at": datetime.now(UTC).isoformat()}
        on_job_finished(event)

    scheduler = WorkerScheduler(on_finished=report, heartbeat_state=state)
    configure_jobs(scheduler, warmup_required=required)
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(run_ouroboros(scheduler.stop))
        await scheduler.serve(heartbeat_path)


if __name__ == '__main__':
    entrypoint()
