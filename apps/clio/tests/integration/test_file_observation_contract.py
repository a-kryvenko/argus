"""Upgrade the deployed file schema, then exercise real collection writes."""
import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic.script import ScriptDirectory
from sqlalchemy.engine import make_url

from tests.support.clio import find_files as find


def assert_retired_donki_rows(connection):
    """DONKI tables keep their rows until 20261225_drop_retired_tables."""
    assert connection.scalars(sa.text('SELECT event_id FROM clio.solar_wind_event')).all() == ['cme1']
    assert connection.scalars(sa.text('SELECT simulation_id FROM clio.enlil_arrival')).all() == ['run1']
    assert connection.execute(sa.text('SELECT endpoint, error FROM clio.donki_poll_status')).all() == [('CME', 'Timeout')]


@pytest.mark.anyio
async def test_deployed_schema_preserves_receipts_and_accepts_current_collection(database, clio_database, object_store, tmp_path):
    _, urls, environment = database
    from clio.files.storage import save

    engine = sa.create_engine(make_url(urls['clio']).set(drivername='postgresql+psycopg'),
                              connect_args={'options': '-csearch_path=clio,public'})
    scripts = ScriptDirectory(str(Path(__file__).resolve().parents[2] / 'src/clio/db/migrations'))
    command = [sys.executable, '-m', 'alembic', '-c',
               str(Path(__file__).resolve().parents[2] / 'alembic.ini')]
    environment = {**environment, 'PYTHONPATH': ''}
    now = datetime(2026, 11, 7, 12, tzinfo=UTC)
    original_id, duplicate_id, derivative_id = uuid4(), uuid4(), uuid4()
    file_ids = [uuid4() for _ in range(7)]
    originals = [
        ('sdo', 'aia171', 'fits.original', 'aia.nrt_171', 'aia_171_nrt'),
        ('sdo_browse', 'aia193', 'jpg.original', 'nasa.aia_browse', 'aia_193_browse'),
        ('gong', 'gong', 'fits.original', 'gong.live', 'gong'),
        ('goes', 'goes', 'json.original', 'goes.live', 'goes'),
        ('donki', None, 'json.original', 'CME', 'donki.CME'),
        ('enlil', None, 'netcdf.original', 'noaa.enlil', 'enlil'),
    ]
    try:
        result = await asyncio.to_thread(subprocess.run, [*command, 'upgrade', '20261102_files'], env=environment,
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        with engine.begin() as connection:
            for file_id in file_ids:
                connection.execute(sa.text('INSERT INTO clio.files VALUES (:id,:time,\'argus-private\',:key)'),
                                   {'id': file_id, 'time': now, 'key': str(file_id)})
            for index, (kind, variable, entity, source, _) in enumerate(originals):
                connection.execute(sa.text('''INSERT INTO clio.file_observation
                    (id,kind,source_product,source_key,received_at,file_id,variable,observed_at,entity,details)
                    VALUES (:id,:kind,:source,:key,:time,:file,:variable,:observed,:entity,
                            jsonb_build_object('sha256', CAST(:checksum AS text), 'complete', true))'''),
                    {'id': original_id if index == 4 else uuid4(), 'kind': kind, 'source': source, 'key': str(index),
                         'time': now, 'file': file_ids[index], 'variable': variable, 'observed': now if variable else None,
                         'entity': entity, 'checksum': 'a'*64})
            # Old poll receipts may share an original. Derivatives are separate files.
            connection.execute(sa.text('''INSERT INTO clio.file_observation
                (id,kind,source_product,source_key,received_at,file_id,entity,details)
                SELECT :id,kind,source_product,'duplicate',received_at,file_id,entity,details
                FROM clio.file_observation WHERE id=:original'''), {'id': duplicate_id, 'original': original_id})
            connection.execute(sa.text('''INSERT INTO clio.file_observation
                (id,kind,source_product,source_key,received_at,file_id,variable,observed_at,entity,details)
                VALUES (:id,'sdo_browse','nasa.aia_browse','derivative',:time,:file,'aia193',:time,
                        'webp.512',jsonb_build_object('sha256', CAST(:checksum AS text), 'complete', true))'''),
                {'id': derivative_id, 'time': now, 'file': file_ids[6], 'checksum': 'a'*64})
            connection.execute(sa.text('''INSERT INTO clio.file_observation
                (id,kind,source_product,source_key,received_at,raw_path,sha256)
                VALUES (:id,'goes','goes.archive','local',:time,'legacy.gz',:checksum)'''),
                {'id': uuid4(), 'time': now, 'checksum': 'b'*64})
        result = await asyncio.to_thread(subprocess.run, [*command, 'upgrade', '20261126_donki_poll_status'], env=environment,
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        poll_id, obsolete_file = uuid4(), uuid4()
        event = {'event_id': 'cme1', 'initial_speed_km_s': 950}
        arrival = {'simulation_id': 'run1', 'model_completed_at': now.isoformat(),
                   'receipts': [{'poll_id': str(poll_id), 'sha256': 'a'*64, 'received_at': now.isoformat()}]}
        sources = {'CME': arrival}
        with engine.begin() as connection:
            connection.execute(sa.text("INSERT INTO clio.donki_poll_status VALUES ('CME', :time, 'Timeout')"), {'time': now})
            connection.execute(sa.text("INSERT INTO clio.files VALUES (:id,:time,'argus-private','obsolete')"),
                               {'id': obsolete_file, 'time': now})
            for observation, source, source_id, file_id, details in (
                ('donki.CME', 'CME', '', file_ids[4], {'kind': 'poll', 'poll_id': str(poll_id),
                    'request_start': (now-timedelta(days=30)).isoformat(), 'request_end': now.isoformat(), 'record_count': 1}),
                ('donki.CME', 'CME', 'cme1', file_ids[4], {'kind': 'event', 'data': event}),
                ('donki.WSAEnlilSimulations', 'WSAEnlilSimulations', 'run1', obsolete_file,
                 {'kind': 'arrival', 'sources': sources, 'data': arrival}),
                ('pending-upload', 'goes.live', None, file_ids[3], {'file_state': 'uploading', 'extra_files': ['webp']}),
                ('pending-delete', 'gong.live', None, file_ids[2], {'file_state': 'deleting'}),
            ):
                connection.execute(sa.text('''INSERT INTO clio.file_observation
                    (id, observation, observed_at, source_product, source_id, file_id, sha256, details)
                    VALUES (:id, :observation, :time, :source, :source_id, :file_id, :checksum, CAST(:details AS jsonb))'''),
                    {'id': uuid4(), 'observation': observation, 'time': now, 'source': source, 'source_id': source_id,
                         'file_id': file_id, 'checksum': 'a'*64, 'details': json.dumps(details)})
        for _ in range(2):
            result = await asyncio.to_thread(subprocess.run, [*command, 'upgrade', '20261223_donki_originals'], env=environment,
                                    capture_output=True, text=True, check=False)
            assert result.returncode == 0, result.stdout + result.stderr

        for _, _, _, source, observation in originals:
            records = (await find(observation))
            assert len(records) == 1 and records[0]['source_product'] == source
            assert records[0]['sha256'] == 'a'*64 and records[0]['observed_at'] == now
        with engine.connect() as connection:
            assert connection.scalar(sa.text('SELECT version_num FROM clio.alembic_version')) == '20261223_donki_originals'
            assert connection.scalar(sa.text('SELECT count(*) FROM clio.file_observation')) == 11
            assert connection.scalar(sa.text('SELECT count(*) FROM clio.file_observation WHERE observation IS NULL')) == 3
            assert connection.scalar(sa.text("SELECT raw_path FROM clio.file_observation WHERE source_key='local'")) == 'legacy.gz'
            assert connection.execute(sa.text("""SELECT poll_id, file_id, record_count
                FROM clio.raw_snapshots WHERE source='nasa.donki.cme' AND changed_at=received_at""")).one() == (poll_id, file_ids[4], 1)
            assert_retired_donki_rows(connection)
            assert connection.scalar(sa.text("SELECT count(*) FROM clio.files WHERE key='obsolete'")) == 0
            assert connection.execute(sa.text("""SELECT observation, state::text, details FROM clio.file_observation
                WHERE observation LIKE 'pending-%' ORDER BY observation""")).all() == [
                    ('pending-delete', 'deleting', {}), ('pending-upload', 'uploading', {'extra_files': ['webp']}),
                ]
        assert not (await find('pending-upload')) and not (await find('pending-delete'))

        result = await asyncio.to_thread(subprocess.run, [*command, 'downgrade', '20261126_donki_poll_status'], env=environment,
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        with engine.connect() as connection:
            assert connection.execute(sa.text("""SELECT source_id, details->>'kind', file_id
                FROM clio.file_observation WHERE source_id IS NOT NULL ORDER BY source_id""")).all() == [
                    ('', 'poll', file_ids[4]), ('cme1', 'event', file_ids[4]), ('run1', 'arrival', file_ids[4]),
                ]
            assert connection.execute(sa.text("""SELECT observation, details->>'file_state'
                FROM clio.file_observation WHERE observation IN ('goes', 'pending-upload', 'pending-delete')
                ORDER BY observation""")).all() == [
                    ('goes', None), ('pending-delete', 'deleting'), ('pending-upload', 'uploading'),
                ]
        result = await asyncio.to_thread(subprocess.run, [*command, 'upgrade', '20261224_hourly_files'], env=environment,
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr

        path = tmp_path/'original.fits'
        path.write_bytes(b'new original')
        saved = (await save(path, observation='aia_171_nrt', observed_at=now, source_product='aia.nrt_171'))
        assert saved['id'] in {row['id'] for row in (await find('aia_171_nrt'))}

        from clio.ouroboros._storage import save_snapshot
        from clio.ouroboros.scouts import Snapshot
        raw = json.dumps([{'activityID': 'cme1', 'startTime': now.isoformat()}]).encode()
        with engine.connect() as connection:
            columns = sa.inspect(connection).get_columns('raw_snapshots', schema='clio')
            assert {column['name'] for column in columns} == {
                'source', 'changed_at', 'received_at', 'checksum', 'file_id',
            }
            assert connection.execute(sa.text("""SELECT file_id, checksum
                FROM clio.raw_snapshots WHERE source='nasa.donki.cme'""")).one() == (file_ids[4], 'a'*64)
        for minute in range(2):
            await save_snapshot(Snapshot('nasa.donki.cme', now+timedelta(minutes=minute), raw, 'application/json'))
            with engine.connect() as connection:
                assert connection.scalar(sa.text(
                    "SELECT received_at FROM clio.raw_snapshots WHERE source='nasa.donki.cme'"
                )) == now + timedelta(minutes=minute)
        for action, target in [('downgrade', '20261223_donki_originals'), ('downgrade', '20261222_raw_snapshots'),
                               ('upgrade', '20261224_hourly_files')]:
            result = await asyncio.to_thread(subprocess.run, [*command, action, target], env=environment,
                                             capture_output=True, text=True, check=False)
            assert result.returncode == 0, result.stdout + result.stderr
            with engine.connect() as connection:
                assert connection.scalar(sa.text(
                    "SELECT received_at FROM clio.raw_snapshots WHERE source='nasa.donki.cme'"
                )) == now + timedelta(minutes=1)
                assert_retired_donki_rows(connection)
        result = await asyncio.to_thread(subprocess.run, [*command, 'upgrade', 'head'], env=environment,
                                         capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        with engine.connect() as connection:
            assert connection.scalar(sa.text('SELECT version_num FROM clio.alembic_version')) == scripts.get_current_head()
            assert connection.scalar(sa.text(
                "SELECT received_at FROM clio.raw_snapshots WHERE source='nasa.donki.cme'"
            )) == now + timedelta(minutes=1)
    finally:
        engine.dispose()
