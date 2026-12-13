"""Drop the old forecast payload column after the S3 backfill."""
import sqlalchemy as sa
from alembic import op

revision = '20261213_artifact_s3_only'
down_revision = '20261212_artifact_object_key'
branch_labels = None
depends_on = None


def upgrade():
    op.execute('LOCK TABLE prophet.forecast_artifact IN ACCESS EXCLUSIVE MODE')
    op.execute("""DO $$
    BEGIN
        IF EXISTS (SELECT 1 FROM prophet.forecast_artifact WHERE csv_gzip IS NOT NULL) THEN
            RAISE EXCEPTION 'Finish migrating PostgreSQL forecast payloads before dropping csv_gzip';
        END IF;
    END;
    $$""")
    op.drop_constraint('artifact_payload', 'forecast_artifact', schema='prophet', type_='check')
    op.create_check_constraint(
        'artifact_payload', 'forecast_artifact',
        """(status='stored' AND object_key IS NOT NULL AND issue_time IS NOT NULL
            AND sha256 IS NOT NULL AND row_count IS NOT NULL AND row_count > 0)
        OR (status='skipped' AND object_key IS NULL)""",
        schema='prophet',
    )
    op.create_index('ix_forecast_artifact_object_key', 'forecast_artifact', ['object_key'], schema='prophet')
    op.drop_column('forecast_artifact', 'csv_gzip', schema='prophet')


def downgrade():
    op.add_column('forecast_artifact', sa.Column('csv_gzip', sa.LargeBinary()), schema='prophet')
    op.drop_index('ix_forecast_artifact_object_key', table_name='forecast_artifact', schema='prophet')
    op.drop_constraint('artifact_payload', 'forecast_artifact', schema='prophet', type_='check')
    op.create_check_constraint(
        'artifact_payload', 'forecast_artifact',
        """(status='stored' AND sha256 IS NOT NULL AND row_count IS NOT NULL AND row_count > 0
            AND (csv_gzip IS NULL) <> (object_key IS NULL))
        OR (status='skipped' AND csv_gzip IS NULL AND object_key IS NULL)""",
        schema='prophet',
    )
