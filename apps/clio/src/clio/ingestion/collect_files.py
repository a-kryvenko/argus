"""Run file collectors and summarize their outcomes."""
from datetime import timedelta
from functools import partial

from clio.ingestion.file_batch import FileReport
from clio.ingestion.report import Attempt, Failure, JobReport, JobStatus
from clio.ingestion.utils.file_observations import latest_sdo_time
from clio.ingestion.utils.products import OBSERVATIONS


async def collect_files(config, observations, *, mode, now) -> JobReport:
    selected = list(dict.fromkeys(observations))
    if any(observation not in config.observations or OBSERVATIONS[observation].kind != 'file'
           for observation in selected):
        raise ValueError('Select configured file observations')
    summary = JobReport(JobStatus.SKIPPED if selected else JobStatus.COMPLETE)
    files = {}
    for observation in selected:
        report = await collect_observation(config, observation, mode=mode, now=now)
        files[observation] = report.details()
        failures = []
        if report.status == JobStatus.PARTIAL:
            failures.append(Failure(observation, 'File observations incomplete', report.latest_observed_at))
        attempts = [Attempt(product, (observation,), error) for product, error in report.source_errors or ()]
        summary = summary.merge(JobReport(report.status, failures, attempts))
    summary.details['files'] = files
    return summary


async def collect_observation(config, observation, *, mode, now) -> FileReport:
    from clio.ingestion.extras import goes, gong, sdo, sdo_browse

    if mode not in ('live', 'backfill'):
        raise ValueError('Use live/backfill')
    definition = OBSERVATIONS[observation]
    policy = config.observations[observation]
    sources = policy.sources.live if mode == 'live' else policy.sources.historical
    if not sources:
        return FileReport(JobStatus.SKIPPED)

    kind = definition.file_kind or observation
    handlers = {
        'goes': goes.collect,
        'gong': gong.collect,
        'sdo': partial(sdo.collect, channel=definition.channel),
        'sdo_browse': partial(sdo_browse.collect, channel=definition.channel),
    }
    collect = handlers[kind]
    for source in sources:
        report = await collect(policy, source=source, mode=mode, now=now)
        if report.status in (JobStatus.BUSY, JobStatus.COMPLETE):
            break

    if report.status != JobStatus.BUSY and kind in ('sdo', 'sdo_browse'):
        await _set_sdo_freshness(observation, policy, sources, report, browse=kind == 'sdo_browse',
                                 mode=mode, now=now)
    return report


async def _set_sdo_freshness(observation, policy, sources, report, *, browse, mode, now):
    latest = await latest_sdo_time(observation, sources, now, browse=browse)
    report.latest_observed_at = latest.isoformat() if latest else None
    if latest is None:
        report.freshness = 'unknown'
    elif latest >= now - timedelta(minutes=policy.freshness_minutes):
        report.freshness = 'fresh'
    else:
        report.freshness = 'stale'
    if mode == 'live' and report.freshness != 'fresh':
        report.status = JobStatus.PARTIAL
