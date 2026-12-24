"""Backfill file observations and summarize their outcomes."""
from clio.backfill import gong, sdo
from clio.backfill.file_batch import FileReport
from clio.products import OBSERVATIONS
from clio.report import Attempt, Failure, JobReport, JobStatus


async def collect_files(config, observations, *, now) -> JobReport:
    selected = list(dict.fromkeys(observations))
    if any(observation not in config.observations or OBSERVATIONS[observation].kind != 'file'
           for observation in selected):
        raise ValueError('Select configured file observations')
    summary = JobReport(JobStatus.SKIPPED if selected else JobStatus.COMPLETE)
    files = {}
    for observation in selected:
        report = await collect_observation(config, observation, now=now)
        files[observation] = report.details()
        failures = []
        if report.status == JobStatus.PARTIAL:
            failures.append(Failure(observation, 'File observations incomplete', report.latest_observed_at))
        attempts = [Attempt(product, (observation,), error) for product, error in report.source_errors or ()]
        summary = summary.merge(JobReport(report.status, failures, attempts))
    summary.details['files'] = files
    return summary


async def collect_observation(config, observation, *, now) -> FileReport:
    channel = OBSERVATIONS[observation].channel
    policy = config.observations[observation]
    report = FileReport(JobStatus.SKIPPED)
    for source in policy.sources.historical:
        if channel:
            report = await sdo.collect(policy, channel=channel, source=source, now=now)
        else:
            report = await gong.collect(policy, source=source, now=now)
        if report.status in (JobStatus.BUSY, JobStatus.COMPLETE):
            break
    return report
