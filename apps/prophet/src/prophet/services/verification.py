"""Score actual published releases; never regenerate historical forecasts."""
import asyncio
import hashlib
import io
import json
import logging
from datetime import UTC, datetime, timedelta
from itertools import groupby
from math import isfinite
from time import monotonic

import pandas as pd
from forecast.evaluation import TARGETS, match_observations, score, validate_predictions
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from prophet.config import load_config
from prophet.db.locks import transaction
from prophet.db.session import get_db_session
from prophet.execution import before_dispatch
from prophet.services.generation.products import VERIFIED_PRODUCTS as PRODUCTS
from prophet.services.inputs.clio import clio_client, read_hourly_history
from prophet.services.releases.artifact_objects import ArtifactObjectReadError
from prophet.services.releases.publication import read_release

logger = logging.getLogger(__name__)

WIND_TARGETS = ('v', 'n', 't', 'bt', 'bz')
OBSERVED_METRICS = (*WIND_TARGETS, 'kp', 'ap', 'dst')
LEGACY_OBSERVATION_SOURCE = 'clio-measurement-hourly-mean-v1'
OBSERVATION_SOURCE = 'clio-normalized-hourly-v1'
VERIFICATION_PROTOCOL = 'published-hourly-v1'
# Stored speed, density and Dst releases reach 120 hours; leads after 96 hours are a reserve
# for missed generations. Use this to select candidate days and plan the initial observation
# read. Check actual leads before scoring.
MAX_LEAD_HOURS = 120
TARGET_TAIL = timedelta(hours=MAX_LEAD_HOURS + 1)


def targets(points: list[dict], start: datetime, end: datetime) -> list[dict]:
    """Use stored hourly values and derive Bs from the hourly mean Bz."""
    rows = []
    for point in points:
        stamp = datetime.fromisoformat(point['time']).astimezone(UTC)
        if not start <= stamp < end or stamp != stamp.replace(minute=0, second=0, microsecond=0):
            continue
        for metric in OBSERVED_METRICS:
            if metric in WIND_TARGETS and point.get('wind_time_basis') != 'l1':
                continue
            value = point.get(metric)
            if value is None or not isfinite(value):
                continue
            if metric == 'bz':
                metric, value = 'bs', max(-value, 0.)
            rows.append({'valid_time': stamp.isoformat(), 'metric': metric, 'value': float(value), 'sample_count': None})
    return rows


def check_progress(deadline):
    before_dispatch()
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError('Verification exceeded its configured time budget')


def read_targets(start, end, *, deadline=None):
    rows = []
    left = start
    while left < end:
        check_progress(deadline)
        right = min(end, left+timedelta(days=366))
        timeout = min(180, max(.1, deadline-monotonic())) if deadline is not None else 180
        with clio_client(timeout=timeout) as client:
            rows.extend(read_hourly_history(client, left, right, OBSERVED_METRICS))
        left = right
    return {'source': OBSERVATION_SOURCE, 'status': 'provisional',
            'points': targets(rows, start, end)}


def issue_day(stamp: datetime) -> datetime:
    return stamp.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


def mature_until(now: datetime) -> datetime:
    """Return the exclusive upper limit for mature UTC issue days."""
    return issue_day(now.astimezone(UTC) - TARGET_TAIL)


async def pending_releases(session, products: tuple[str, ...], start: datetime, end: datetime):
    result = await session.execute(text('''SELECT r.product,r.id,r.issue_time
        FROM forecast_release r
        WHERE r.product=ANY(:products) AND r.issue_time >= :start AND r.issue_time < :end
        AND EXISTS (
            SELECT 1 FROM jsonb_array_elements_text(r.artifact_names) AS expected(name)
            JOIN forecast_artifact a ON a.run_id=r.run_id AND a.name=expected.name AND a.status='stored'
            WHERE NOT EXISTS (
                SELECT 1 FROM forecast_verification v
                WHERE v.release_id=r.id AND v.artifact=a.name
                AND v.report->>'forecast_sha256'=a.sha256
                AND (v.report->>'source'=:legacy_source OR (
                    v.report->>'protocol'=:protocol AND v.report->'counts'->>'pending'='0'
                ))
            )
        )
        ORDER BY r.issue_time,r.id'''), {
            'products': list(products), 'start': start, 'end': end,
            'legacy_source': LEGACY_OBSERVATION_SOURCE, 'protocol': VERIFICATION_PROTOCOL,
        })
    return result.all()


async def verify(selection='solar-wind-speed', *, writer, now=None, deadline=None):
    if selection not in (*PRODUCTS, 'all'):
        raise ValueError('Select a supported product')
    config = load_config()
    days = config.verification_days
    now = now or datetime.now(UTC)
    if now.utcoffset() is None:
        raise ValueError('now must include timezone')
    products = PRODUCTS if selection == 'all' else (selection,)
    start = now.astimezone(UTC) - timedelta(days=days)
    async with get_db_session() as session, session.begin():
        releases = await pending_releases(session, products, start, mature_until(now))
    summary = {'status': 'ok' if releases else 'up_to_date', 'releases': len(releases), 'skipped_releases': 0,
               'from': start.isoformat(), 'days': [], 'products': {}, 'evaluated_at': now.isoformat(),
               'source': OBSERVATION_SOURCE}
    if not releases:
        return summary
    # Freeze older evidence when rechecking long verification windows.
    cutoff = now.astimezone(UTC) - timedelta(days=config.verification_refresh_days)
    retained_from = cutoff.replace(minute=0, second=0, microsecond=0)
    if retained_from < cutoff:
        retained_from += timedelta(hours=1)
    for day, batch in groupby(releases, key=lambda release: issue_day(release[2])):
        check_progress(deadline)
        end = day + timedelta(days=1) + TARGET_TAIL
        observed = await asyncio.to_thread(read_targets, max(day, retained_from), end,
                                           **({} if deadline is None else {'deadline': deadline}))
        await _verify_day(batch, observed, summary, retained_from=retained_from, end=end,
                          writer=writer, now=now, deadline=deadline)
        summary['days'].append(day.date().isoformat())
    return summary


async def _verify_day(releases, observed, summary, *, retained_from, end, writer, now, deadline):
    columns = ['valid_time', 'metric', 'value', 'sample_count']
    truth = pd.DataFrame(observed['points'], columns=columns)
    for product, release_id, _ in releases:
        check_progress(deadline)
        try:
            release = await read_release(product, release_id)
        except ArtifactObjectReadError as exc:
            logger.warning('Skipping verification for %s release %s: %s', product, release_id, exc)
            summary['skipped_releases'] += 1
            continue
        predictions = []
        for artifact in release.artifacts:
            check_progress(deadline)
            if artifact.name not in TARGETS:
                raise ValueError('No observed target protocol for ' + artifact.name)
            prediction = validate_predictions(pd.read_csv(io.StringIO(artifact.csv_text)), artifact.name)
            predictions.append((artifact, prediction))
        target_end = max(prediction.valid_time.max() for _, prediction in predictions) + timedelta(hours=1)
        if target_end > now:
            logger.info('Deferring forecast %s release %s until %s', product, release_id, target_end.isoformat())
            summary['skipped_releases'] += 1
            continue
        if target_end > end:
            extra = await asyncio.to_thread(read_targets, max(end, retained_from), target_end,
                                            **({} if deadline is None else {'deadline': deadline}))
            truth = pd.concat([truth, pd.DataFrame(extra['points'], columns=columns)], ignore_index=True)
            end = target_end
        for artifact, prediction in predictions:
            check_progress(deadline)
            subset = truth[truth.metric.eq(TARGETS[artifact.name])]
            async with transaction(writer) as session:
                previous = await session.scalar(text('''SELECT report FROM forecast_verification
                    WHERE release_id=:release_id AND artifact=:name FOR UPDATE'''),
                    {'release_id': release_id, 'name': artifact.name})
                # The earlier minute-derived evidence cannot be reproduced from the hourly rows.
                if (previous and previous['forecast_sha256'] == artifact.sha256
                        and previous['source'] == LEGACY_OBSERVATION_SOURCE and observed['source'] == OBSERVATION_SOURCE):
                    continue
                if (previous and previous['forecast_sha256'] == artifact.sha256
                        and previous['source'] == observed['source']):
                    subset = retain_expired_targets(subset, previous['pairs'], retained_from)
                matched = match_observations(prediction, subset, as_of=now)
                records = json.loads(matched.to_json(orient='records', date_format='iso'))
                evidence_sha256 = hashlib.sha256(
                    json.dumps(records, sort_keys=True, allow_nan=False).encode()
                ).hexdigest()
                # The pairs include both predictions and observation states, so revisions
                # and newly closed hours still trigger scoring. Check the stored counters
                # separately because older or incomplete reports may disagree with their pairs.
                prior_counts = (previous or {}).get('counts') or {}
                if (previous and previous.get('protocol') == VERIFICATION_PROTOCOL
                        and previous.get('evidence_sha256') == evidence_sha256
                        and prior_counts.get('pending') == 0
                        and {'total', 'verified', 'missing'} <= prior_counts.keys()
                        and 'tables' in previous):
                    scoring = {'counts': prior_counts, 'tables': previous['tables']}
                else:
                    scoring = score(matched, artifact.name)
                report = {'protocol': VERIFICATION_PROTOCOL, 'release_id': str(release_id),
                          'source': observed['source'], 'observation_status': observed['status'],
                          'forecast_sha256': artifact.sha256, 'model_info': artifact.model_info,
                          'evidence_sha256': evidence_sha256, **scoring, 'pairs': records}
                await session.execute(text('''INSERT INTO forecast_verification
                    (release_id,artifact,evaluated_at,report) VALUES (:release_id,:name,:now,:report)
                    ON CONFLICT (release_id,artifact) DO UPDATE
                    SET evaluated_at=EXCLUDED.evaluated_at,report=EXCLUDED.report
                    WHERE forecast_verification.evaluated_at <= EXCLUDED.evaluated_at''')
                    .bindparams(bindparam('report', type_=JSONB)),
                    {'release_id': release_id, 'name': artifact.name, 'now': now, 'report': report})
            totals = summary['products'].setdefault(product, {}).setdefault(
                artifact.name, dict.fromkeys(('total', 'verified', 'missing', 'pending'), 0))
            for key, value in report['counts'].items():
                totals[key] += value


def retain_expired_targets(current, previous_pairs, retained_from):
    known = set(pd.to_datetime(current.valid_time, utc=True, format='mixed'))
    retained = {}
    for pair in previous_pairs:
        if pair.get('state') != 'verified' or pair.get('value') is None:
            continue
        time = pd.Timestamp(pair['valid_time'])
        if time.tzinfo is None:
            time = time.tz_localize('UTC')
        if time < retained_from and time not in known:
            retained[time] = {'valid_time': time.isoformat(), 'value': pair['value'],
                              'sample_count': pair.get('sample_count')}
    if not retained:
        return current
    prior = pd.DataFrame(retained.values())
    return prior if current.empty else pd.concat([current, prior], ignore_index=True)
