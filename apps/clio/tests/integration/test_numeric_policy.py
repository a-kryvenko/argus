from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from clio.backfill.providers._contract import sample, samples_frame
from clio.config import ClioObservations, load_observation_config
from clio.db.models.measurement import Measurement
from clio.db.session import get_db_session
from clio.ingestion import cleanup
from clio.ingestion.utils.products import OBSERVATIONS
from sqlalchemy import func, insert, select

NOW = datetime(2026, 12, 1, tzinfo=UTC)
NUMERIC_METRICS = [metric for metric, definition in OBSERVATIONS.items() if definition.kind == 'numeric']


@pytest.mark.parametrize('modified_maximum', [False, True])
def test_provider_samples_follow_the_catalog(monkeypatch, modified_maximum):
    if modified_maximum:
        monkeypatch.setitem(OBSERVATIONS, 'n', replace(OBSERVATIONS['n'], max_value=5))

    times = pd.date_range(NOW, periods=9, freq='min')
    samples = [None, float('nan'), float('-inf'), -1, 0, 5, 9, 10, float('inf')]
    for metric in NUMERIC_METRICS:
        accepts = OBSERVATIONS[metric].accepts
        matching = {stamp for stamp, value in zip(times, samples, strict=True)
                    if value is not None and accepts(value)}
        frame = samples_frame(sample(metric, stamp, value) for stamp, value in zip(times, samples, strict=True))
        assert set(frame.loc[frame.quality.isna(), 'observed_at']) == matching


@pytest.mark.anyio
@pytest.mark.parametrize('anyio_backend', ['asyncio'])
async def test_numeric_cleanup_retains_the_backfill_window(file_database):
    defaults = load_observation_config().observations
    settings = ClioObservations(observations={
        'xrs_a': {**defaults['xrs_a'].model_dump(), 'backfill_days': 10, 'resolution_minutes': 60},
        'bz': {**defaults['bz'].model_dump(), 'backfill_days': 10},
    })
    with file_database.begin() as connection:
        rows = [
            {'metric': 'xrs_a', 'value': 1e-6, 'observed_at': at, 'source_product': 'goes.xrs'}
            for at in pd.date_range(NOW - timedelta(days=10), NOW, freq='h', inclusive='left')
        ]
        rows += [
            {'metric': 'bz', 'value': -1, 'observed_at': NOW - timedelta(days=days), 'source_product': 'omni.hourly'}
            for days in (10, 11)
        ]
        connection.execute(insert(Measurement), rows)

    report = await cleanup.cleanup(settings, NOW)
    assert report.details['live_removed'] == 1
    async with get_db_session() as session:
        retained = await session.scalars(select(Measurement.observed_at).where(Measurement.metric == 'bz'))
        assert retained.all() == [NOW - timedelta(days=10)]
        xrs = await session.scalar(select(func.count()).where(Measurement.metric == 'xrs_a'))
        assert xrs == 10 * 24
