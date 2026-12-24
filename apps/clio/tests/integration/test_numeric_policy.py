from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from clio import cleanup
from clio.backfill.providers._contract import sample, samples_frame
from clio.config import ClioObservations, load_observation_config
from clio.db.models.raw_observation import RawObservation
from clio.db.session import get_db_session
from clio.products import OBSERVATIONS
from sqlalchemy import insert, select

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
async def test_raw_cleanup_retains_published_means_longer_than_live_samples(file_database):
    defaults = load_observation_config().observations
    settings = ClioObservations(observations={
        metric: {**defaults[metric].model_dump(), 'backfill_days': 10} for metric in ('bz', 's10_81mean')
    })
    with file_database.begin() as connection:
        connection.execute(insert(RawObservation), [
            {'metric': metric, 'source': source, 'value': '1', 'quality': 'good',
             'observed_at': NOW - timedelta(days=days), 'received_at': NOW}
            for metric, source in (('wind.bz', 'swpc.rtsw.mag'), ('solar.s10.81mean', 'set.solfsmy'))
            for days in (6, 7, 10, 11)
        ])

    report = await cleanup.cleanup(settings, NOW)
    assert report.details['live_removed'] == 4
    async with get_db_session() as session:
        retained = await session.execute(select(RawObservation.metric, RawObservation.observed_at))
        assert set(retained.tuples()) == {
            ('wind.bz', NOW - timedelta(days=6)),
            *(('solar.s10.81mean', NOW - timedelta(days=days)) for days in (6, 7, 10)),
        }
