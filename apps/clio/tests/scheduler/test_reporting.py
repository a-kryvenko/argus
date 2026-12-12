from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from apscheduler.events import EVENT_JOB_EXECUTED
from clio.ingestion.report import Attempt, Failure, JobReport, JobStatus
from clio.scheduler import worker


@pytest.fixture
def job_report(monkeypatch):
    scope = Mock()
    monkeypatch.setattr(worker.sentry_sdk, "isolation_scope", lambda: nullcontext(scope))
    monkeypatch.setattr(worker.sentry_sdk, "capture_message", Mock())

    def report(job_id, result):
        worker.on_job_finished(SimpleNamespace(code=EVENT_JOB_EXECUTED, job_id=job_id, retval=result))
        worker.sentry_sdk.capture_message.assert_called_once_with(
            "Scheduler job completed with failures", level="warning",
        )
        return scope.set_context.call_args.args[1]

    return report


def test_stale_live_measurements_include_failed_metrics_and_their_sources(job_report, caplog):
    metrics = ["proton_10mev", "proton_100mev"]
    stale = "2026-12-05T05:30:00+00:00"
    protons = {"product": "goes.protons", "metrics": metrics, "accepted_measurements": 10}
    details = job_report("collect:proton_10mev|proton_100mev|xrs_b", JobReport(
        JobStatus.PARTIAL,
        failures=[Failure(metrics[0], "No fresh measurement", stale), Failure(metrics[1], "No fresh measurement")],
        attempts=[Attempt("goes.protons", tuple(metrics), details={"accepted_measurements": 10}),
                  Attempt("goes.xrs", ("xrs_b",), details={"accepted_measurements": 120})],
    ))
    assert {failure["target"]: failure["latest_observed_at"] for failure in details["failures"]} == {
        "proton_10mev": stale, "proton_100mev": None,
    }
    assert details["source_attempts"] == [protons]
    assert "goes.protons" in caplog.text and stale in caplog.text


def test_live_write_error_includes_only_its_short_diagnostic(job_report, caplog):
    metrics = ["proton_10mev", "proton_100mev"]
    error = "40P01 deadlock detected"
    attempt = {"product": "goes.protons", "metrics": metrics, "accepted_measurements": 144}
    details = job_report("collect:proton_10mev|proton_100mev", JobReport(
        JobStatus.PARTIAL,
        failures=[Failure(metric, "No fresh measurement") for metric in metrics],
        attempts=[Attempt("goes.protons", tuple(metrics), error + "\n[SQL: INSERT INTO measurement ...]",
                          details={"accepted_measurements": 144})],
    ))
    assert details["source_attempts"] == [{**attempt, "error": error}]
    assert error in caplog.text and "INSERT" not in caplog.text


@pytest.mark.parametrize("job_id", ["collect:kp", "backfill", "normalize", "cleanup", "donki"])
def test_each_job_reports_one_failure_list(job_report, job_id):
    report = JobReport(JobStatus.PARTIAL, failures=[Failure("source", "offline")])
    assert job_report(job_id, report)["failures"] == [
        {"target": "source", "message": "offline", "latest_observed_at": None},
    ]


@pytest.mark.parametrize(("left", "right", "expected"), [
    (JobStatus.SKIPPED, JobStatus.SKIPPED, JobStatus.SKIPPED),
    (JobStatus.SKIPPED, JobStatus.COMPLETE, JobStatus.COMPLETE),
    (JobStatus.COMPLETE, JobStatus.BUSY, JobStatus.BUSY),
    (JobStatus.BUSY, JobStatus.PARTIAL, JobStatus.PARTIAL),
])
def test_merge_keeps_most_important_status(left, right, expected):
    assert JobReport(left).merge(JobReport(right)).status == expected
    assert JobReport(right).merge(JobReport(left)).status == expected


def test_job_report_rejects_overlapping_detail_keys():
    with pytest.raises(ValueError, match='downloaded'):
        JobReport(details={'downloaded': 1}).merge(JobReport(details={'downloaded': 2}))
