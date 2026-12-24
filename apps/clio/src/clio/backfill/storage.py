"""Stored values that a numeric backfill completes but never replaces."""
from datetime import datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from clio.db.models.observation import Observation
from clio.db.models.raw_observation import RawObservation
from clio.ingestion.normalize import WIND_BASIS, WIND_METRICS
from clio.ingestion.utils.products import PRODUCTS
from clio.ingestion.utils.slots import floor_slot
from clio.observationcatalog import RAW_METRICS, RAW_SOURCES

RAW_NAMES = {series['id']: raw for raw, series in RAW_METRICS.items()}
SCOUTS = {product: scout for scout, product in RAW_SOURCES.items()}
BATCH_SIZE = 1000


async def load_stored(session: AsyncSession, since: datetime, until: datetime, *,
                      hourly: list[str], native: list[str]) -> pd.DataFrame:
    """Read hourly metrics from observations and finer ones from good raw samples."""
    statements = []
    for model, metrics in ((Observation, hourly), (RawObservation, native)):
        if metrics:
            statement = select(model.metric, model.value, model.observed_at).where(
                model.metric.in_([RAW_NAMES[metric] for metric in metrics]),
                model.observed_at >= since, model.observed_at < until,
            )
            statements.append(statement.where(model.quality == 'good') if model is RawObservation else statement)
    rows = [row for statement in statements for row in await session.execute(statement)]
    frame = pd.DataFrame(rows, columns=['metric', 'value', 'observed_at'])
    return frame.assign(metric=frame.metric.map(lambda raw: RAW_METRICS[raw]['id']),
                        value=pd.to_numeric(frame.value, errors='coerce'))


async def store(session: AsyncSession, records: pd.DataFrame, *, native: list[str]) -> int:
    """Insert missing values and return how many were added."""
    hours: dict[tuple[datetime, str], str] = {}
    samples = []
    for row in records.itertuples(index=False):
        metric = RAW_NAMES[row.metric]
        if row.metric in native:
            samples.append({
                'observed_at': row.observed_at, 'received_at': row.received_at, 'metric': metric,
                'value': str(row.value), 'source': SCOUTS[row.source_product], 'quality': 'good',
                'spacecraft': row.spacecraft if isinstance(row.spacecraft, str) else None,
            })
            continue
        hour = floor_slot(row.observed_at, 60)
        hours.setdefault((hour, metric), str(row.value))
        if metric in WIND_METRICS:
            hours[hour, WIND_BASIS] = PRODUCTS[row.source_product].wind_basis or 'legacy'
    values = [{'observed_at': hour, 'metric': metric, 'value': value} for (hour, metric), value in hours.items()]

    added = 0
    for model, rows in ((Observation, values), (RawObservation, samples)):
        for offset in range(0, len(rows), BATCH_SIZE):
            batch = insert(model).values(rows[offset:offset + BATCH_SIZE]).on_conflict_do_nothing()
            result = await session.execute(batch.returning(model.metric))
            added += sum(metric != WIND_BASIS for metric in result.scalars())
    return added
