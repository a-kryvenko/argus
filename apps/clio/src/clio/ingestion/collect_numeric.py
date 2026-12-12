"""Fetch live sources, select by slot and priority, and store only selected samples."""
import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

import pandas as pd
from requests import RequestException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError, StatementError

from clio.db.session import get_db_session
from clio.ingestion.report import Attempt, Failure, JobReport, JobStatus
from clio.ingestion.utils.measurements import WritePolicy, write_measurements
from clio.ingestion.utils.products import OBSERVATIONS, PRODUCTS, SOURCE_INTERVALS
from clio.ingestion.utils.samples import clean_records

logger = logging.getLogger(__name__)

@asynccontextmanager
async def product_session(product):
    """Hold the source lock until this product's write commits."""
    async with get_db_session() as session:
        lock_key = PRODUCTS[product].lock
        lock = await session.execute(text('SELECT pg_try_advisory_xact_lock(:key)'), {'key': lock_key})
        if not lock.scalar_one():
            yield None
            return
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


SOURCE_ERRORS = (RequestException, OSError, ValueError, KeyError, RuntimeError, SQLAlchemyError)
SELECTED_COLUMNS = ['metric', 'value', 'observed_at', 'source_product', 'received_at', 'quality', 'spacecraft']


async def fetch(fetchers, start, end):
    """Fetch independently of database writes."""
    async def receive(load):
        try:
            return await load(start, end)
        except SOURCE_ERRORS as exc:
            return exc

    results = await asyncio.gather(*(receive(load) for load in fetchers.values()))
    return dict(zip(fetchers, results, strict=True))


def select(frames, metrics, policies, start, now):
    """Choose values by priority and retain explicit rejections for unfilled slots."""
    first_slots = {}
    expected = {}
    for metric in metrics:
        step = pd.Timedelta(minutes=policies[metric].live_resolution_minutes)
        first_slots[metric] = pd.Timestamp(start).ceil(step)
        expected[metric] = max(0, (pd.Timestamp(now).floor(step) - first_slots[metric]) // step + 1)
    fresh_since = {metric: now - timedelta(minutes=policies[metric].freshness_minutes)
                   - SOURCE_INTERVALS.get(metric, timedelta()) for metric in metrics}
    covered = {metric: set() for metric in metrics}
    fresh = set()
    rows, attempts = [], []
    rejections = {}
    for rank in range(max(len(policies[m].sources.live) for m in metrics)):
        products = {}
        for metric in metrics:
            sources = policies[metric].sources.live
            if len(covered[metric]) >= expected[metric] or rank >= len(sources):
                continue
            product = sources[rank]
            definition = PRODUCTS.get(product)
            if definition and definition.standby and metric in fresh:
                continue
            if product in frames:
                products.setdefault(product, []).append(metric)

        for product, selected in products.items():
            frame = frames[product]
            if isinstance(frame, Exception):
                attempts.append(Attempt(product, tuple(selected), str(frame)))
                continue
            accepted = {metric: set() for metric in selected}
            before = len(rows)
            for row in frame.itertuples(index=False):
                if row.metric not in accepted:
                    continue
                stamp = pd.Timestamp(row.observed_at)
                if stamp.tzinfo is None:
                    raise ValueError('Loader returned a timezone-naive observation')
                observed = stamp.tz_convert('UTC')
                slot = observed.floor(f'{policies[row.metric].live_resolution_minutes}min')
                if observed > now or slot < first_slots[row.metric] or slot in covered[row.metric]:
                    continue
                quality = getattr(row, 'quality', None)
                record = {
                    'metric': row.metric, 'value': row.value, 'observed_at': observed,
                    'source_product': product, 'received_at': getattr(row, 'received_at', now),
                    'quality': quality, 'spacecraft': getattr(row, 'spacecraft', None),
                }
                if quality in ('flagged', 'missing'):
                    key = (row.metric, slot)
                    if key not in rejections or rejections[key]['source_product'] == product:
                        rejections[key] = {**record, 'value': None}
                elif pd.notna(row.value) and OBSERVATIONS[row.metric].accepts(row.value):
                    rows.append(record)
                    accepted[row.metric].add(slot)
                    if observed >= fresh_since[row.metric]:
                        fresh.add(row.metric)
            for metric, slots in accepted.items():
                covered[metric].update(slots)
            attempts.append(Attempt(product, tuple(selected), details={'accepted_measurements': len(rows) - before}))

    valid = pd.DataFrame(rows, columns=SELECTED_COLUMNS)
    latest = {m: valid.loc[valid.metric == m, 'observed_at'].max() for m in metrics}
    latest_times = {m: None if pd.isna(t) else t.isoformat() for m, t in latest.items()}
    failures = [Failure(m, 'No fresh measurement', latest_times[m]) for m in metrics if m not in fresh]
    rows.extend(row for (metric, slot), row in rejections.items() if slot not in covered[metric])
    return pd.DataFrame(rows, columns=SELECTED_COLUMNS), JobReport(
        JobStatus.PARTIAL if failures else JobStatus.COMPLETE,
        failures, attempts, {
            'latest_observed_at': latest_times,
            'missing_live_slots': {m: expected[m] - len(covered[m]) for m in metrics},
        },
    )


async def _fetch_frames(metrics, policies, fetchers, start, now):
    sources = list(dict.fromkeys(source for metric in metrics for source in policies[metric].sources.live))
    standby = {name for name in sources if name in PRODUCTS and PRODUCTS[name].standby}
    frames = await fetch({name: fetchers[name] for name in sources if name in fetchers and name not in standby},
                         start, now)
    if standby:
        _, report = select(frames, metrics, policies, start, now)
        needed = {source for failure in report.failures for source in policies[failure.target].sources.live}
        frames.update(await fetch(
            {name: fetchers[name] for name in sources if name in fetchers and name in standby & needed}, start, now,
        ))
    return frames


class _LiveWriteError(RuntimeError):
    """A failed database write that can be retried through another source."""


async def _store_live_product(product: str, native: pd.DataFrame) -> int | None:
    if native.empty:
        return 0
    try:
        async with product_session(product) as session:
            if session is None:
                return None
            records = native.astype(object).where(pd.notna(native), None).to_dict('records')
            written = await write_measurements(session, records, policy=WritePolicy.LIVE)
            await session.commit()
            return written
    except SQLAlchemyError as exc:
        # SQLAlchemy appends the entire batch and its parameters to statement errors.
        cause = exc.orig if isinstance(exc, StatementError) and exc.orig is not None else exc
        message = str(cause).partition('\n')[0] or type(cause).__name__
        sqlstate = getattr(cause, 'sqlstate', None)
        prefix = f'Database write failed ({sqlstate})' if sqlstate else 'Database write failed'
        raise _LiveWriteError(f'{prefix}: {message}') from exc


async def collect_numeric(config, metrics, *, now=None) -> JobReport:
    metrics = list(dict.fromkeys(metrics))
    if not metrics or any(m not in config.observations or OBSERVATIONS[m].kind != 'numeric' for m in metrics):
        raise ValueError('Select observations configured in clio.observations')
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError('now must include a timezone')
    now = now.astimezone(UTC)
    lookback = timedelta(days=config.retention.live_days)
    for metric in metrics:
        freshness = timedelta(minutes=config.observations[metric].freshness_minutes)
        lookback = max(lookback, freshness + SOURCE_INTERVALS.get(metric, timedelta()))
    start = now - lookback

    def fetcher(product):
        async def read(start, end):
            definition = PRODUCTS[product]
            stop = end + timedelta(microseconds=1)
            frame = await asyncio.to_thread(definition.live, start, stop)
            received_at = datetime.now(UTC)
            return clean_records(frame, start, stop, definition.metrics).assign(received_at=received_at)

        return read

    policies = config.observations
    fetchers = {name: fetcher(name) for name, product in PRODUCTS.items() if product.live}
    frames = await _fetch_frames(metrics, policies, fetchers, start, now)
    downloaded = sum(len(frame) for frame in frames.values() if not isinstance(frame, Exception))
    persisted = set()
    stored = 0
    busy = set()
    while True:
        selected, report = select(frames, metrics, policies, start, now)
        pending = selected.drop(index=[
            index for index, row in selected.iterrows()
            if (row.source_product, row.metric, row.observed_at) in persisted
        ])
        failed = False
        for product, samples in pending.groupby('source_product', sort=False):
            if product in busy:
                continue
            try:
                written = await _store_live_product(product, samples)
            except _LiveWriteError as exc:
                logger.warning('Live source %s could not be stored: %s', product, exc)
                frames[product] = exc
                failed = True
            else:
                if written is None:
                    busy.add(product)
                    continue
                stored += written
                persisted.update((product, row.metric, row.observed_at) for row in samples.itertuples())
        if not failed:
            break
        _, remaining = select(frames, metrics, policies, start, now)
        needed = {source for failure in remaining.failures for source in policies[failure.target].sources.live}
        fallback = await fetch({
            name: fetchers[name] for name in sorted(needed - frames.keys()) if name in fetchers
        }, start, now)
        downloaded += sum(len(frame) for frame in fallback.values() if not isinstance(frame, Exception))
        frames.update(fallback)

    if busy:
        if report.status == JobStatus.COMPLETE:
            report.status = JobStatus.BUSY
        report.details['busy_products'] = sorted(busy)
    report.details.update(
        downloaded_measurements=downloaded,
        selected_measurements=len(selected),
        stored_measurements=stored,
    )
    return report
