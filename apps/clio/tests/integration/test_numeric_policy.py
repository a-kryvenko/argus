from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest
from clio.config import ClioObservations, load_observation_config
from clio.db.models.measurement import Measurement
from clio.db.models.normalized_observation import NormalizedObservation
from clio.ingestion import backfill_numeric, cleanup
from clio.ingestion.utils.measurements import _invalid_stored_value
from clio.ingestion.utils.products import OBSERVATIONS
from clio.providers._contract import sample, samples_frame
from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

NOW = datetime(2026, 12, 1, tzinfo=UTC)
NUMERIC_METRICS = [metric for metric, definition in OBSERVATIONS.items() if definition.kind == 'numeric']


@pytest.mark.parametrize('modified_maximum', [False, True])
def test_python_provider_and_postgres_follow_the_same_catalog(file_database, monkeypatch, modified_maximum):
    if modified_maximum:
        monkeypatch.setitem(OBSERVATIONS, 'n', replace(OBSERVATIONS['n'], max_value=5))

    times = pd.date_range(NOW, periods=9, freq='min')
    samples = [None, float('nan'), float('-inf'), -1, 0, 5, 9, 10, float('inf')]
    rows = []
    expected = set()
    for metric in NUMERIC_METRICS:
        accepts = OBSERVATIONS[metric].accepts
        matching = {stamp for stamp, value in zip(times, samples, strict=True)
                    if value is not None and accepts(value)}
        frame = samples_frame(sample(metric, stamp, value) for stamp, value in zip(times, samples, strict=True))
        assert set(frame.loc[frame.quality.isna(), 'observed_at']) == matching
        rows.extend({'metric': metric, 'observed_at': stamp.to_pydatetime(), 'value': value}
                    for stamp, value in zip(times, samples, strict=True))
        expected.update((metric, stamp) for stamp in matching)

    with file_database.begin() as connection:
        connection.execute(insert(Measurement), rows)
        accepted = connection.execute(
            select(Measurement.metric, Measurement.observed_at).where(~_invalid_stored_value())
        )
        assert set(accepted) == expected


@pytest.mark.anyio
@pytest.mark.parametrize('anyio_backend', ['asyncio'])
async def test_numeric_cleanup_retains_the_backfill_window(file_database, monkeypatch):
    defaults = load_observation_config().observations
    settings = ClioObservations(observations={
        'xrs_a': {**defaults['xrs_a'].model_dump(), 'backfill_days': 10, 'resolution_minutes': 60},
        'bz': {**defaults['bz'].model_dump(), 'backfill_days': 10},
    })
    with file_database.begin() as connection:
        NormalizedObservation.__table__.create(connection)
        rows = [
            {'metric': 'xrs_a', 'value': 1e-6, 'observed_at': at, 'source_product': 'goes.xrs'}
            for at in pd.date_range(NOW - timedelta(days=10), NOW, freq='h', inclusive='left')
        ]
        rows += [
            {'metric': 'bz', 'value': -1, 'observed_at': NOW - timedelta(days=days), 'source_product': 'omni.hourly'}
            for days in (10, 11)
        ]
        connection.execute(insert(Measurement), rows)

    engine = create_async_engine(
        file_database.url, connect_args={'options': '-csearch_path=clio,public'},
    )
    sessions = async_sessionmaker(engine)
    monkeypatch.setattr(cleanup, 'get_db_session', sessions)
    archive = Mock(side_effect=AssertionError('Existing GOES slots should not be downloaded'))
    monkeypatch.setattr(backfill_numeric, 'historical_loaders', archive)

    try:
        report = await cleanup.cleanup(settings, NOW)
        assert report.details['live_removed'] == 1
        async with sessions() as session:
            retained = await session.scalars(select(Measurement.observed_at).where(Measurement.metric == 'bz'))
            assert retained.all() == [NOW - timedelta(days=10)]
            filled = await backfill_numeric.backfill_numeric(session, settings, ['xrs_a'], now=NOW)
            assert filled.status == 'complete'
        archive.assert_not_called()
    finally:
        await engine.dispose()


@pytest.mark.anyio
async def test_live_fallback_only_writes_uncovered_slots(file_database, monkeypatch):
    from clio.ingestion import collect_numeric

    config = load_observation_config()
    primary, fallback = config.observations['dst'].sources.live
    earlier = NOW - timedelta(minutes=1)
    for product, records in (
        (primary, [sample('dst', NOW, -10)]),
        (fallback, [sample('dst', NOW, -11), sample('dst', earlier, -13)]),
    ):
        definition = collect_numeric.PRODUCTS[product]
        monkeypatch.setitem(collect_numeric.PRODUCTS, product, replace(definition, live=Mock(return_value=samples_frame(records))))

    report = await collect_numeric.collect_numeric(config, ['dst'], now=NOW)
    assert report.details['stored_measurements'] == 2
    with file_database.connect() as connection:
        assert connection.execute(
            select(Measurement.source_product, Measurement.observed_at, Measurement.value)
            .where(Measurement.metric == 'dst').order_by(Measurement.observed_at)
        ).all() == [(fallback, earlier, -13), (primary, NOW, -10)]


@pytest.mark.anyio
async def test_live_busy_primary_keeps_fallback_out_of_covered_slot(file_database, monkeypatch):
    from clio.ingestion import collect_numeric
    from clio.ingestion.report import JobStatus

    config = load_observation_config()
    primary, fallback = config.observations['dst'].sources.live
    for product, value in ((primary, -10), (fallback, -11)):
        definition = collect_numeric.PRODUCTS[product]
        loader = Mock(return_value=samples_frame([sample('dst', NOW, value)]))
        monkeypatch.setitem(collect_numeric.PRODUCTS, product, replace(definition, live=loader))

    with file_database.begin() as connection:
        connection.execute(select(func.pg_advisory_xact_lock(collect_numeric.PRODUCTS[primary].lock)))
        report = await collect_numeric.collect_numeric(config, ['dst'], now=NOW)
        assert connection.execute(select(Measurement.source_product)).all() == []
    assert report.status == JobStatus.BUSY
    assert report.details['busy_products'] == [primary]
