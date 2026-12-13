import subprocess
import sys

import psycopg
import pytest

from tests.support.database import ROOT, database, runtime
from tests.support.migrations import migration_sql

__all__ = ['database']


def test_prophet_cleanup_preserves_forecast_history(tmp_path):
    result = migration_sql('prophet', '20260929_prophet_product_slots:head', tmp_path)
    assert result.returncode == 0, result.stderr
    dropped = [line.strip() for line in result.stdout.splitlines() if line.startswith('DROP TABLE')]
    assert dropped == [f'DROP TABLE prophet.{table};' for table in (
        'scheduled_job', 'forecast_slot', 'current_forecast')]
    dropped_columns = [line.strip() for line in result.stdout.splitlines() if 'DROP COLUMN' in line]
    assert dropped_columns == [
        'ALTER TABLE prophet.forecast_run DROP COLUMN scheduled_slot;',
        'ALTER TABLE prophet.forecast_run DROP COLUMN scheduled_product;',
        'ALTER TABLE prophet.forecast_artifact DROP COLUMN csv_gzip;',
    ]


def test_artifact_issue_time_migration_is_reversible(tmp_path):
    old = '20261124_verification_summary'
    new = '20261212_artifact_issue_time'
    (tmp_path / 'upgrade').mkdir()
    (tmp_path / 'downgrade').mkdir()
    upgrade = migration_sql('prophet', f'{old}:{new}', tmp_path / 'upgrade')
    downgrade = migration_sql('prophet', f'{new}:{old}', tmp_path / 'downgrade', action='downgrade')
    assert upgrade.returncode == 0, upgrade.stderr
    assert downgrade.returncode == 0, downgrade.stderr
    assert 'ALTER TABLE prophet.forecast_artifact ADD COLUMN issue_time TIMESTAMP WITH TIME ZONE;' in upgrade.stdout
    assert 'SET issue_time=r.issue_time' in upgrade.stdout
    assert 'ALTER TABLE prophet.forecast_artifact DROP COLUMN issue_time;' in downgrade.stdout


def test_artifact_object_key_migration_preserves_payloads(database):
    dsn, passwords, environment = database
    old = '20261212_artifact_issue_time'
    new = '20261212_artifact_object_key'
    alembic = [sys.executable, '-m', 'alembic', '-c', str(ROOT / 'apps/prophet/alembic.ini')]

    def migrate(action, revision):
        return subprocess.run(
            [*alembic, action, revision], cwd=ROOT, env={**environment, 'PYTHONPATH': ''},
            capture_output=True, text=True, check=False,
        )

    result = migrate('upgrade', old)
    assert result.returncode == 0, result.stderr
    with runtime(dsn, 'prophet', passwords) as conn:
        run_id = conn.execute("""INSERT INTO prophet.forecast_run
            (id,scope,product,trigger,started_at,status,provenance)
            VALUES (gen_random_uuid(),'test','dst','manual',now(),'running','{}') RETURNING id""").fetchone()[0]
        payload = b'test payload'
        checksum = 'a' * 64
        conn.execute("""INSERT INTO prophet.forecast_artifact
            (run_id,name,status,created_at,csv_gzip,sha256,row_count,model_info)
            VALUES (%s,'dst_quantile','stored',now(),%s,%s,1,'{}')""", (run_id, payload, checksum))

        result = migrate('upgrade', new)
        assert result.returncode == 0, result.stderr
        select = """SELECT csv_gzip,object_key FROM prophet.forecast_artifact WHERE run_id=%s"""
        assert conn.execute(select, (run_id,)).fetchone() == (payload, None)

        key = f'prophet/forecasts/dst/{run_id}/dst_quantile.csv.gz'
        update = """UPDATE prophet.forecast_artifact
            SET status=%s,csv_gzip=%s,object_key=%s,sha256=%s,row_count=%s WHERE run_id=%s"""
        for invalid in (
            ('stored', payload, key, checksum, 1),
            ('stored', None, None, checksum, 1),
            ('stored', None, key, None, 1),
            ('stored', None, key, checksum, None),
            ('stored', None, key, checksum, 0),
            ('skipped', None, key, None, None),
            ('skipped', payload, None, None, None),
        ):
            with pytest.raises(psycopg.errors.CheckViolation, match='artifact_payload'):
                conn.execute(update, (*invalid, run_id))
        conn.execute(update, ('skipped', None, None, None, None, run_id))
        conn.execute(update, ('stored', None, key, checksum, 1, run_id))

        final = '20261213_artifact_s3_only'
        result = migrate('upgrade', final)
        assert result.returncode != 0
        assert 'artifact_payload' in result.stderr
        assert conn.execute(select, (run_id,)).fetchone() == (None, key)

        conn.execute(update, ('stored', payload, None, checksum, 1, run_id))
        result = migrate('upgrade', final)
        assert result.returncode != 0
        assert 'Finish migrating PostgreSQL forecast payloads' in result.stderr
        assert conn.execute(select, (run_id,)).fetchone() == (payload, None)

        conn.execute(update, ('stored', None, key, checksum, 1, run_id))
        issue_time = conn.execute("""UPDATE prophet.forecast_artifact SET issue_time=now()
            WHERE run_id=%s RETURNING issue_time""", (run_id,)).fetchone()[0]
        result = migrate('upgrade', final)
        assert result.returncode == 0, result.stderr
        with pytest.raises(psycopg.errors.UndefinedColumn):
            conn.execute(select, (run_id,))
        with pytest.raises(psycopg.errors.CheckViolation, match='artifact_payload'):
            conn.execute('UPDATE prophet.forecast_artifact SET issue_time=NULL WHERE run_id=%s', (run_id,))
        conn.execute('VACUUM (FULL, ANALYZE) prophet.forecast_artifact')
        assert conn.execute("""SELECT object_key,issue_time FROM prophet.forecast_artifact
            WHERE run_id=%s""", (run_id,)).fetchone() == (key, issue_time)

        result = migrate('downgrade', new)
        assert result.returncode == 0, result.stderr
        result = migrate('downgrade', old)
        assert result.returncode != 0
        assert 'artifact_payload' in result.stderr
        assert conn.execute(select, (run_id,)).fetchone() == (None, key)

        conn.execute(update, ('stored', payload, None, checksum, 1, run_id))
        result = migrate('downgrade', old)
        assert result.returncode == 0, result.stderr
        assert conn.execute("""SELECT csv_gzip FROM prophet.forecast_artifact
            WHERE run_id=%s""", (run_id,)).fetchone() == (payload,)
        with pytest.raises(psycopg.errors.UndefinedColumn):
            conn.execute(select, (run_id,))
