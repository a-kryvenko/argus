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
from clio.db.models.raw_observation import RawObservation
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

pytestmark = pytest.mark.skipif(not os.getenv('TEST_DATABASE_ADMIN_DSN'), reason='Disposable PostgreSQL required')
NOW = datetime(2026, 9, 1, tzinfo=UTC)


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


def test_history_copy_preserves_hours_aggregated_from_raw_samples(database_url):
    engine = sa.create_engine(database_url)
    aggregated = NOW + timedelta(hours=1)
    with engine.begin() as conn:
        conn.execute(sa.text('CREATE SCHEMA clio'))
        conn.execute(sa.text('SET search_path TO clio'))
        migrate(conn, '20261224_raw_spacecraft')
        conn.execute(sa.text("""
            INSERT INTO normalized_observation (observed_at,bx,by,bz,v,n,t,kp,dst,ap,f10_7,wind_time_basis)
            VALUES (:at,-3,4,0,400.5,1,3000,1.9,-12.5,2.9,110,:basis)
        """), [{'at': NOW, 'basis': None}, {'at': aggregated, 'basis': 'near_earth'}])
        conn.execute(sa.text("INSERT INTO observations (observed_at,metric,value) VALUES (:at,:metric,:value)"), [
            {'at': aggregated, 'metric': 'wind.basis', 'value': 'l1'},
            {'at': aggregated, 'metric': 'wind.v', 'value': '500.0'},
            {'at': aggregated, 'metric': 'geo.kp', 'value': '4.0'},
        ])
        migrate(conn, '20261224_observation_history', '20261224_raw_spacecraft')
        hours = {}
        for row in conn.execute(sa.text('SELECT observed_at, metric, value FROM observations')):
            hours.setdefault(row.observed_at, {})[row.metric] = row.value
    engine.dispose()
    assert hours[NOW] == {
        'wind.basis': 'legacy', 'wind.bx': '-3', 'wind.by': '4', 'wind.bz': '0',
        'wind.v': '400.5', 'wind.n': '1', 'wind.t': '3000',
        'geo.kp': '1.9', 'geo.ap': '2.9', 'geo.dst': '-12.5', 'solar.f107': '110',
    }
    assert hours[aggregated] == {
        'wind.basis': 'l1', 'wind.v': '500.0', 'geo.kp': '4.0',
        'geo.ap': '2.9', 'geo.dst': '-12.5', 'solar.f107': '110',
    }


def test_file_migration_references_originals_from_their_hours(database_url):
    engine = sa.create_engine(database_url)
    before_hour, duplicate, hidden, goes = (uuid4() for _ in range(4))
    with engine.begin() as conn:
        conn.execute(sa.text('CREATE SCHEMA clio'))
        conn.execute(sa.text('SET search_path TO clio'))
        migrate(conn, '20261224_observation_history')
        for name, file_id, at, state in (
            # An exposure just before 01:00 belongs to that hour.
            ('aia_171_nrt', before_hour, NOW + timedelta(minutes=59), 'ready'),
            ('aia_171_nrt', duplicate, NOW + timedelta(hours=1, minutes=1), 'ready'),
            ('gong', hidden, NOW, 'deleting'), ('goes', goes, NOW, 'ready'),
        ):
            conn.execute(sa.text("INSERT INTO files (id,timestamp,bucket,key) VALUES (:id,:at,'private',:key)"),
                         {'id': file_id, 'at': at, 'key': str(file_id)})
            conn.execute(sa.text("""INSERT INTO file_observation
                (id,observation,observed_at,source_product,state,file_id,sha256)
                VALUES (:id,:name,:at,'source',CAST(:state AS clio.file_observation_state),:file,:checksum)"""),
                {'id': uuid4(), 'name': name, 'at': at, 'state': state, 'file': file_id, 'checksum': 'a'*64})
        migrate(conn, '20261224_hourly_files', '20261224_observation_history')
        assert conn.execute(sa.text('SELECT observed_at, metric, value FROM observations')).all() == [
            (NOW + timedelta(hours=1), 'sdo.aia.171.nrt', str(before_hour)),
        ]
        assert set(conn.scalars(sa.text('SELECT observation FROM file_observation'))) == {
            'sdo.aia.171.nrt', 'gong.zqs', 'goes'}
    engine.dispose()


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


def test_backfill_and_cleanup_lifecycle(database_url, project_config, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    import pandas as pd
    from clio.backfill import numeric as backfill
    from clio.backfill.storage import RAW_NAMES
    from clio.config import load_observation_config
    from clio.db.models.file import File
    from clio.db.models.file_observation import FileObservation
    from clio.db.models.observation import Observation
    from clio.ingestion import cleanup as cleanup_operation
    from clio.observationcatalog import NORMALIZED_METRICS

    config = load_observation_config().model_copy(deep=True)
    config.observations = {m: config.observations[m] for m in NORMALIZED_METRICS}
    for policy in config.observations.values():
        policy.backfill_days = 2
        policy.sources.historical = ['omni.hourly']
    now = NOW + timedelta(days=100)
    clock = Mock(wraps=datetime)
    clock.now.return_value = now
    monkeypatch.setattr(backfill, 'datetime', clock)
    start = now - timedelta(days=2)
    archived = pd.DataFrame([{'metric': metric, 'observed_at': start+timedelta(hours=h), 'value': 2.}
                             for h in range(48) for metric in NORMALIZED_METRICS])
    provider = Mock()
    provider.return_value = archived
    monkeypatch.setattr(backfill, 'historical_loaders', lambda: {'omni.hourly': provider})
    expected = {metric: 48 * 60 // config.observations[metric].resolution_minutes for metric in NORMALIZED_METRICS}

    async def verify():
        engine = create_async_engine(database_url)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        monkeypatch.setattr(cleanup_operation, 'get_db_session', factory)
        monkeypatch.setattr(cleanup_operation, 'cleanup_files', AsyncMock(return_value={'failed': 0}))
        try:
            async with engine.begin() as conn:
                for model in (Measurement, RawObservation, Observation, File, FileObservation):
                    await conn.run_sync(model.__table__.create)
            existing = start + timedelta(hours=3)
            async with factory() as session:
                session.add(Observation(observed_at=existing, metric="wind.bz", value="7"))
                await session.commit()
                report = await backfill.backfill_numeric(session, config, list(NORMALIZED_METRICS), now=now)
                assert report.status == 'complete'
                filled = await session.execute(sa.select(Observation.metric, sa.func.count()).group_by(Observation.metric))
                assert set(filled.all()) == {(RAW_NAMES[metric], count) for metric, count in expected.items()} | {
                    ("wind.basis", 48)}
                assert await session.scalar(sa.select(Observation.value).where(
                    Observation.observed_at == existing, Observation.metric == "wind.bz")) == "7"
                await backfill.backfill_numeric(session, config, list(NORMALIZED_METRICS), now=now)
                provider.assert_called_once()
                boundary = now - timedelta(days=6)
                old = now - timedelta(days=7)
                ancient = now - timedelta(days=90)
                session.add_all([
                    Measurement(metric='bz', value=1., observed_at=old, source_product='swpc.rtsw_mag'),
                    Measurement(metric='bz', value=1., observed_at=boundary, source_product='swpc.rtsw_mag'),
                    Measurement(metric='bz', value=2., observed_at=ancient, source_product='omni.hourly'),
                    Measurement(metric='v', value=3., observed_at=ancient, source_product=None),
                    Observation(observed_at=now-timedelta(days=61), metric="wind.bz", value="2"),
                    Observation(observed_at=now-timedelta(days=60), metric="wind.bz", value="2"),
                ])
                await session.commit()
            report = (await cleanup_operation.cleanup(config, now)).details
            assert report['live_removed'] == 2 and report['normalized_removed'] == 1
            async with factory() as session:
                rows = (await session.scalars(sa.select(Measurement).where(Measurement.observed_at <= boundary))).all()
                assert {(r.metric, r.observed_at) for r in rows} == {('bz', boundary), ('v', ancient)}
                assert await session.scalar(sa.select(Observation.observed_at).order_by(
                    Observation.observed_at).limit(1)) == now-timedelta(days=60)
        finally:
            await engine.dispose()
    asyncio.run(verify())


def test_hourly_migration_keeps_legacy_tables(database_url):
    engine = sa.create_engine(database_url)
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE SCHEMA clio")
        conn.exec_driver_sql("SET search_path TO clio")
        migrate(conn, "head")
        inspector = sa.inspect(conn)
        assert {"normalized_observation", "measurement", "observations"} <= set(inspector.get_table_names(schema="clio"))
        assert [c["name"] for c in inspector.get_columns("observations", schema="clio")] == [
            "id", "observed_at", "metric", "value",
        ]
    engine.dispose()
