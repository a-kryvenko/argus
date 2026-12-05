from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from apscheduler.events import EVENT_JOB_EXECUTED

from clio.scheduler import worker


@pytest.fixture
def job_report(monkeypatch):
    scope = Mock()
    monkeypatch.setattr(worker.sentry_sdk, "isolation_scope", lambda: nullcontext(scope))
    monkeypatch.setattr(worker.sentry_sdk, "capture_message", Mock())

    def report(job_id, **result):
        worker.on_job_finished(SimpleNamespace(code=EVENT_JOB_EXECUTED, job_id=job_id, retval=result))
        return scope.set_context.call_args.args[1]

    return report


def test_stale_live_measurements_include_failed_metrics_and_their_sources(job_report, caplog):
    metrics = ["proton_10mev", "proton_100mev"]
    stale = "2026-12-05T05:30:00+00:00"
    latest = {"proton_10mev": stale, "proton_100mev": None}
    protons = {"product": "goes.protons", "metrics": metrics, "accepted_measurements": 10}
    xrs = {"product": "goes.xrs", "metrics": ["xrs_b"], "accepted_measurements": 120}
    details = job_report(
        "collect:proton_10mev|proton_100mev|xrs_b", status="partial", failed_metrics=metrics,
        latest_observed_at={**latest, "xrs_b": "2026-12-05T06:00:00+00:00"}, source_attempts=[protons, xrs],
    )
    assert details["latest_observed_at"] == latest
    assert details["source_attempts"] == [protons]
    assert "goes.protons" in caplog.text and stale in caplog.text


def test_live_write_error_includes_only_its_short_diagnostic(job_report, caplog):
    metrics = ["proton_10mev", "proton_100mev"]
    error = "40P01 deadlock detected"
    attempt = {"product": "goes.protons", "metrics": metrics, "accepted_measurements": 144}
    details = job_report(
        "collect:proton_10mev|proton_100mev", status="partial", failed_metrics=metrics,
        latest_observed_at=dict.fromkeys(metrics),
        source_attempts=[{**attempt, "error": error + "\n[SQL: INSERT INTO measurement ...]"}],
    )
    assert details["source_attempts"] == [{**attempt, "error": error}]
    assert error in caplog.text and "INSERT" not in caplog.text
