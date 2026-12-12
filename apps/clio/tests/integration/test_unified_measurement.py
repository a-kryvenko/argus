"""Migration and canonical observation contracts on a disposable database."""
import asyncio
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from clio.db.models.measurement import Measurement
from clio.ingestion.utils.measurements import (
    WritePolicy,
    load_measurements,
    write_measurements,
)
from clio.providers.solar_wind import parse_records
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

pytestmark = pytest.mark.skipif(not os.getenv('TEST_DATABASE_ADMIN_DSN'), reason='Disposable PostgreSQL required')
NOW = datetime(2026, 9, 1, tzinfo=UTC)


def wind_rows(payload, received):
    frame = parse_records('mag', payload, received).assign(received_at=received, source_product='swpc.rtsw_mag')
    return frame.astype(object).where(frame.notna(), None).to_dict('records')


@pytest.fixture
def database_url():
    import psycopg
    from psycopg import sql
    admin = sa.make_url(os.environ['TEST_DATABASE_ADMIN_DSN'])
    name = 'test_unified_' + uuid4().hex
    with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as connection:
        connection.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
    url = admin.set(database=name, drivername='postgresql+psycopg')
    try:
        yield url
    finally:
        with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as connection:
            connection.execute(sql.SQL('DROP DATABASE {} WITH (FORCE)').format(sql.Identifier(name)))


def migrate(connection, target, start='base'):
    scripts = ScriptDirectory(str(Path(__file__).resolve().parents[2] / 'src/clio/db/migrations'))
    with Operations.context(MigrationContext.configure(connection)):
        for revision in reversed(list(scripts.iterate_revisions(target, start))):
            revision.module.upgrade()


def test_migration_transfers_selected_values_before_removing_tables(database_url):
    engine = sa.create_engine(database_url)
    with engine.begin() as conn:
        conn.execute(sa.text('CREATE SCHEMA clio'))
        conn.execute(sa.text('SET search_path TO clio'))
        migrate(conn, '20260929_gong_snapshot')
        seed = """
            INSERT INTO measurement(metric,value,observed_at,source_product) VALUES
                ('bz',99,:at,'swpc.propagated_magnetic'), ('kp',2,:at,'swpc.kp'), ('f10_7',150,:at,'gfz.f107');
            INSERT INTO measurement_receipt VALUES ('f10_7',:at,:at);
            INSERT INTO solar_wind_observation(kind,observed_at,spacecraft,active,received_at,"values",raw) VALUES
                ('mag',:at,'A',true,:at,'{"bz": -4,"bt": 6,"bx": null,"by": 1}', '{"overall_quality": 0}'),
                ('mag',:at,'B',false,:at,'{"bz": 99}', '{}');
            INSERT INTO geomagnetic_observation(metric,interval_start,interval_end,value,quality,received_at,raw) VALUES
                ('kp',:at,:at + interval '3h',3.33,'unverified',:at,'{"a_running": 18,"station_count": 8}'),
                ('dst',:at,:at + interval '1h',null,'missing',:at,'{}');
        """
        for statement in seed.split(';'):
            if statement.strip():
                conn.execute(sa.text(statement), {'at': NOW})
        migrate(conn, '20261003_unified_measurement', '20260929_gong_snapshot')
        tables = set(sa.inspect(conn).get_table_names(schema='clio'))
        assert not tables.intersection({'measurement_receipt', 'solar_wind_observation', 'geomagnetic_observation',
                                       'solar_wind_aggregate', 'solar_wind_retired_hour', 'solar_wind_aggregate_pending'})
        rows = {r.metric: r for r in conn.execute(sa.text('SELECT * FROM measurement'))}
        assert rows['bz'].value == -4
        assert rows['bx'].value is None and rows['bx'].quality == 'missing'
        assert rows['kp'].value == 3.33 and rows['ap'].value == 18
        assert rows['dst'].value is None and rows['dst'].quality == 'missing'
        assert rows['f10_7'].received_at == NOW
    engine.dispose()


def test_statistics_and_receipts_use_only_canonical_measurements(database_url):
    engine = sa.create_engine(database_url)
    with engine.begin() as conn:
        conn.execute(sa.text('CREATE SCHEMA clio'))
        conn.execute(sa.text('SET search_path TO clio'))
        migrate(conn, 'head')
    engine.dispose()

    async def verify():
        engine = create_async_engine(database_url, connect_args={'options': '-csearch_path=clio,public,pg_catalog,pg_temp'})
        factory = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with factory() as session:
                payload = [{'time_tag': (NOW+timedelta(minutes=i)).isoformat(),
                                'source': 'A' if i < 2 else 'B', 'active': True, 'bx_gsm': None, 'by_gsm': None, 'bt': None,
                                'bz_gsm': value, 'overall_quality': 1 if i == 2 else 0}
                           for i, value in enumerate([-8, 2, 99, None, -2])]
                received = NOW+timedelta(hours=1)
                assert await write_measurements(session, wind_rows(payload, received), policy=WritePolicy.LIVE) == 20
                await session.commit()
                received += timedelta(hours=1)
                assert await write_measurements(session, wind_rows(payload, received), policy=WritePolicy.LIVE) == 0
                await session.commit()
                receipt = await session.scalar(sa.select(Measurement.received_at).where(Measurement.metric == 'bz').limit(1))
                assert receipt == NOW+timedelta(hours=1)
                frame = await load_measurements(session, NOW)
                assert frame.loc[frame.metric.eq('bz') & frame.quality.isna(), 'value'].tolist() == [-8, 2, -2]
                assert frame.loc[frame.metric.eq('bz') & frame.quality.notna(), 'quality'].tolist() == ['flagged', 'missing']
                session.add_all([Measurement(metric=metric, value=2, observed_at=NOW,
                    received_at=NOW+timedelta(minutes=5), source_product=source)
                    for metric, source in [('kp', 'swpc.kp'), ('ap', 'swpc.kp'), ('dst', 'swpc.dst')]])
                await session.commit()
                rows = (await session.execute(sa.select(Measurement.metric, Measurement.value).where(
                    Measurement.metric.in_(['kp', 'ap', 'dst']), Measurement.observed_at == NOW))).all()
                assert dict(rows) == {'kp': 2., 'ap': 2., 'dst': 2.}
                payload[0]['bz_gsm'] = -10
                assert await write_measurements(session, wind_rows(payload, received), policy=WritePolicy.LIVE) == 1
                await session.commit()
                receipt = await session.scalar(sa.select(Measurement.received_at).where(
                    Measurement.metric == 'bz', Measurement.observed_at == NOW))
                assert receipt == NOW+timedelta(hours=2)
                session.add(Measurement(metric='bz', value=1.5, observed_at=NOW, source_product='omni.hourly'))
                await session.commit()
                payload[0]['overall_quality'] = 1
                await write_measurements(session, wind_rows(payload, received+timedelta(minutes=1)), policy=WritePolicy.LIVE)
                await session.commit()
                results = await session.scalars(sa.select(Measurement).where(
                    Measurement.metric == 'bz', Measurement.observed_at == NOW))
                by_source = {r.source_product: r for r in results}
                assert by_source['omni.hourly'].value == 1.5
                assert by_source['swpc.rtsw_mag'].value is None
                assert by_source['swpc.rtsw_mag'].quality == 'flagged'
                assert by_source['swpc.rtsw_mag'].spacecraft == 'A'
        finally:
            await engine.dispose()
    asyncio.run(verify())


def test_unused_solar_indices_migration_preserves_populated_columns_and_can_downgrade(database_url):
    engine = sa.create_engine(database_url)
    scripts = ScriptDirectory(str(Path(__file__).resolve().parents[2] / 'src/clio/db/migrations'))
    revision = scripts.get_revision('20261128_unused_solar_indices').module
    with engine.begin() as connection:
        connection.exec_driver_sql('CREATE SCHEMA clio')
        connection.exec_driver_sql("""
            CREATE TABLE clio.normalized_observation
                (observed_at timestamptz, kp double precision, s10 double precision,
                 m10 double precision, y10 double precision)
        """)
        connection.exec_driver_sql(
            "INSERT INTO clio.normalized_observation VALUES ('2026-09-01T00:00Z', 2, 100, NULL, NULL)"
        )
        with Operations.context(MigrationContext.configure(connection)):
            with pytest.raises(sa.exc.DBAPIError, match='Cannot remove populated solar index columns'), connection.begin_nested():
                revision.upgrade()
            connection.exec_driver_sql('UPDATE clio.normalized_observation SET s10 = NULL')
            revision.upgrade()
            assert connection.exec_driver_sql('SELECT kp FROM clio.normalized_observation').scalar_one() == 2
            assert {column['name'] for column in sa.inspect(connection).get_columns(
                'normalized_observation', schema='clio',
            )} == {'observed_at', 'kp'}
            revision.downgrade()
        assert connection.exec_driver_sql('SELECT kp, s10, m10, y10 FROM clio.normalized_observation').one() == (
            2, None, None, None,
        )
    engine.dispose()


def test_backfill_normalize_and_cleanup_lifecycle(database_url, project_config, monkeypatch):
    from unittest.mock import Mock

    import pandas as pd
    from clio.config import load_observation_config
    from clio.db.models.file import File
    from clio.db.models.file_observation import FileObservation
    from clio.db.models.normalized_observation import NormalizedObservation
    from clio.ingestion import backfill_numeric as backfill
    from clio.ingestion import cleanup as cleanup_operation
    from clio.ingestion import normalize as normalized
    from clio_contracts.observationcatalog import MODEL_INPUT_METRICS

    config = load_observation_config().model_copy(deep=True)
    config.observations = {m: config.observations[m] for m in MODEL_INPUT_METRICS}
    for policy in config.observations.values():
        policy.backfill_days = 2
        policy.sources.historical = ['omni.hourly']
    now = NOW + timedelta(days=100)
    clock = Mock(wraps=datetime)
    clock.now.return_value = now
    monkeypatch.setattr(backfill, 'datetime', clock)
    start = now - timedelta(days=2)
    archived = pd.DataFrame([{'metric': metric, 'observed_at': start+timedelta(hours=h), 'value': 2.}
                             for h in range(48) for metric in MODEL_INPUT_METRICS])
    provider = Mock()
    provider.return_value = archived
    monkeypatch.setattr(backfill, 'historical_loaders', lambda: {'omni.hourly': provider})

    async def verify():
        engine = create_async_engine(database_url)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(cleanup_operation, 'get_db_session', factory)
        monkeypatch.setattr(normalized, 'get_db_session', factory)
        try:
            async with engine.begin() as conn:
                for model in (Measurement, NormalizedObservation, File, FileObservation):
                    await conn.run_sync(model.__table__.create)
            existing = start + timedelta(hours=3)
            async with factory() as session:
                session.add(NormalizedObservation(observed_at=existing, **{m: 7. for m in MODEL_INPUT_METRICS}))
                await session.commit()
                report = await backfill.backfill_numeric(session, config, list(MODEL_INPUT_METRICS), now=now)
                assert report.status == 'complete'
                assert await session.scalar(sa.select(sa.func.count()).select_from(NormalizedObservation)) == 1
                await normalized.refresh_normalized_observations(config, now)
                assert await session.scalar(sa.select(sa.func.count()).select_from(NormalizedObservation)) == 48
                original = await session.get(NormalizedObservation, existing)
                assert original.bz == 2. and original.wind_time_basis == 'near_earth'
                # Filling a missing hourly row must also work when all raw history is already stored.
                await session.execute(sa.delete(NormalizedObservation).where(NormalizedObservation.observed_at == start))
                await session.commit()
                await backfill.backfill_numeric(session, config, list(MODEL_INPUT_METRICS), now=now)
                provider.assert_called_once()
                await normalized.refresh_normalized_observations(config, now)
                assert await session.scalar(sa.select(NormalizedObservation.bz).where(
                    NormalizedObservation.observed_at == start)) == 2.
                live_hour = now - timedelta(hours=1)
                session.add_all([Measurement(metric=m, value=5., observed_at=live_hour+timedelta(
                    minutes=15 if m in ('bx', 'by', 'bz', 'n', 'v', 't') else 0),
                    source_product=config.observations[m].sources.live[0], received_at=now)
                    for m in MODEL_INPUT_METRICS])
                await session.commit()
                await normalized.refresh_normalized_observations(config, now)
                assert await session.scalar(sa.select(NormalizedObservation.bz).where(
                    NormalizedObservation.observed_at == live_hour)) == 5.
                assert await session.scalar(sa.select(NormalizedObservation.bz).where(
                    NormalizedObservation.observed_at == existing)) == 2.
                assert await session.scalar(sa.select(Measurement.value).where(
                    Measurement.metric == 'bz', Measurement.observed_at == live_hour)) == 2.
                await write_measurements(session, [{'metric': 'bz', 'value': None, 'quality': 'flagged',
                    'observed_at': live_hour+timedelta(minutes=15), 'source_product': 'swpc.rtsw_mag',
                    'received_at': now}], policy=WritePolicy.LIVE)
                await session.commit()
                await normalized.refresh_normalized_observations(config, now)
                rebuilt = await session.get(NormalizedObservation, live_hour)
                assert rebuilt.bz == 2. and rebuilt.wind_time_basis == 'near_earth'
                boundary = now - timedelta(days=6)
                old = now - timedelta(days=7)
                ancient = now - timedelta(days=90)
                session.add_all([
                    Measurement(metric='bz', value=1., observed_at=old, source_product='swpc.rtsw_mag'),
                    Measurement(metric='bz', value=1., observed_at=boundary, source_product='swpc.rtsw_mag'),
                    Measurement(metric='bz', value=2., observed_at=ancient, source_product='omni.hourly'),
                    Measurement(metric='v', value=3., observed_at=ancient, source_product=None),
                    NormalizedObservation(observed_at=now-timedelta(days=61), **{m: 2. for m in MODEL_INPUT_METRICS}),
                    NormalizedObservation(observed_at=now-timedelta(days=60), **{m: 2. for m in MODEL_INPUT_METRICS}),
                ])
                await session.commit()
            report = (await cleanup_operation.cleanup(config, now)).details
            assert report['live_removed'] == 2 and report['normalized_removed'] == 1
            async with factory() as session:
                rows = (await session.scalars(sa.select(Measurement).where(Measurement.observed_at <= boundary))).all()
                assert {(r.metric, r.observed_at) for r in rows} == {('bz', boundary), ('v', ancient)}
                assert await session.scalar(sa.select(NormalizedObservation.observed_at).order_by(
                    NormalizedObservation.observed_at).limit(1)) == now-timedelta(days=60)
        finally:
            await engine.dispose()
    asyncio.run(verify())
