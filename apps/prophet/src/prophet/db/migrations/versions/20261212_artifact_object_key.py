"""Allow artifact payloads to live in PostgreSQL or object storage."""
import sqlalchemy as sa
from alembic import op

revision = '20261212_artifact_object_key'
down_revision = '20261212_artifact_issue_time'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('forecast_artifact', sa.Column('object_key', sa.Text()), schema='prophet')
    op.drop_constraint('artifact_payload', 'forecast_artifact', schema='prophet', type_='check')
    op.create_check_constraint(
        'artifact_payload', 'forecast_artifact',
        """(status='stored' AND sha256 IS NOT NULL AND row_count IS NOT NULL AND row_count > 0
            AND (csv_gzip IS NULL) <> (object_key IS NULL))
        OR (status='skipped' AND csv_gzip IS NULL AND object_key IS NULL)""",
        schema='prophet',
    )


def downgrade():
    op.drop_constraint('artifact_payload', 'forecast_artifact', schema='prophet', type_='check')
    # Restoring the old constraint fails before dropping any reference still in use.
    op.create_check_constraint(
        'artifact_payload', 'forecast_artifact',
        """(status='stored' AND csv_gzip IS NOT NULL AND sha256 IS NOT NULL AND row_count > 0)
        OR (status='skipped' AND csv_gzip IS NULL)""",
        schema='prophet',
    )
    op.drop_column('forecast_artifact', 'object_key', schema='prophet')
