"""Prepare rolling accuracy documents from saved verification reports."""
import asyncio
from datetime import UTC, datetime, timedelta
from time import monotonic

import pandas as pd
from forecast.evaluation import score
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from prophet.config import load_config
from prophet.db.session import get_db_session
from prophet.execution import execute
from prophet.schemas.forecast_release import PRODUCT_ARTIFACTS
from prophet.schemas.forecast_verification import (
    ForecastVerification,
    VerificationGroup,
    VerificationLead,
)
from prophet.services.verification import OBSERVATION_SOURCE

# Forecasts are published up to 96 hours ahead; later leads only cover missed generations.
PUBLISHED_HOURS = 96


async def publish_verification_summary(*, deadline: float, now: datetime | None = None) -> int:
    """Publish one complete set of summaries from a consistent source snapshot."""
    now = now or datetime.now(UTC)
    start = now - timedelta(days=load_config().verification_days)
    products = tuple(product for product in PRODUCT_ARTIFACTS if product != 'solar-wind-events')
    reports = await asyncio.to_thread(
        execute, _build_documents, products, start, now,
        timeout_seconds=max(0.001, deadline-monotonic()),
    )
    async with get_db_session() as session, session.begin():
        await session.execute(text("""INSERT INTO forecast_verification_summary (product,as_of,report)
            VALUES (:product,:as_of,:report)
            ON CONFLICT (product) DO UPDATE SET as_of=EXCLUDED.as_of,report=EXCLUDED.report
            WHERE forecast_verification_summary.as_of < EXCLUDED.as_of""").bindparams(
                bindparam('report', type_=JSONB),
            ), reports)
    return len(reports)


def _build_documents(products, start, now):
    """Child entry point: large reports must not stay in the command's memory."""
    from common.db.session import dispose_engine

    async def build():
        try:
            async with get_db_session() as session, session.begin():
                await session.execute(text('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY'))
                await session.execute(text('SET LOCAL statement_timeout=10000'))
                return [await _build_document(session, product, start, now) for product in products]
        finally:
            await dispose_engine()

    return asyncio.run(build())


async def _build_document(session, product, start, now):
    # Include releases before the window whose forecast horizons enter it.
    query = await session.execute(text("""SELECT v.artifact,v.evaluated_at,v.report,r.issue_time
        FROM forecast_verification v JOIN forecast_release r ON r.id=v.release_id
        WHERE r.product=:product AND r.issue_time >= :start AND r.issue_time <= :now
        ORDER BY r.issue_time,r.id,v.artifact"""), {
            'product': product, 'start': start-timedelta(hours=PUBLISHED_HOURS), 'now': now,
        })
    report = summarize(query.mappings().all(), product, start, now)
    return {'product': product, 'as_of': now, 'report': report.model_dump(mode='json')}


def summarize(rows, product: str, start: datetime, now: datetime) -> ForecastVerification:
    """Score each model version over valid times in the window."""
    versions = {}
    for row in rows:
        info = row['report'].get('model_info') or {}
        versions.setdefault((row['artifact'], info.get('model'), info.get('sha256')), []).append(row)
    groups = [_score_version(*version, entries, start, now) for version, entries in versions.items()]
    return ForecastVerification(product=product, start=start, end=now,
                                groups=[group for group in groups if group is not None])


def _score_version(artifact, model, digest, entries, start, now) -> VerificationGroup | None:
    # Build and filter one frame per model version instead of one per release.
    pairs = [pair for entry in entries for pair in entry['report']['pairs']]
    if not pairs:
        return None
    frame = pd.DataFrame(pairs)
    frame['_release'] = [index for index, entry in enumerate(entries)
                         for _ in entry['report']['pairs']]
    times = pd.to_datetime(frame.valid_time, utc=True)
    frame = frame[(times >= start) & (times < now)].copy()
    if frame.empty:
        return None
    included = frame['_release'].unique()
    normalized = [index for index in included if entries[index]['report'].get('source') == OBSERVATION_SOURCE]
    if normalized:
        frame = frame[frame['_release'].isin(normalized)]
        included = normalized
    scored = score(frame, artifact)
    return VerificationGroup(
        artifact=artifact, model=model, model_sha256=digest,
        last_issue_time=max(entries[index]['issue_time'] for index in included),
        releases=len(included), evaluated_at=max(entries[index]['evaluated_at'] for index in included),
        counts=scored['counts'], by_lead_hour=_lead_scores(frame, scored['tables']))


def _lead_scores(frame, tables) -> list[VerificationLead]:
    leads = {}
    for lead, part in frame.groupby('lead_hours', sort=True):
        counts = {state: int(part.state.eq(state).sum())
                  for state in ('verified', 'missing', 'pending')}
        counts['total'] = len(part)
        leads[int(lead)] = VerificationLead(lead_hours=int(lead), counts=counts)
    for table, records in tables.items():
        for record in records:
            values = {key: value for key, value in record.items()
                      if key not in ('lead_hours', 'n', 'scheduled', 'reliability')}
            point = leads[record['lead_hours']]
            if table == 'regression.csv':
                point.continuous = values
            else:
                point.binary[table.removeprefix('threshold_').removesuffix('.csv')] = values
    return list(leads.values())
