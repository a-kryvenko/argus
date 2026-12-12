"""Store artifact issue times independently of the CSV payload."""
import sqlalchemy as sa
from alembic import op

revision = '20261212_artifact_issue_time'
down_revision = '20261124_verification_summary'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('forecast_artifact', sa.Column('issue_time', sa.DateTime(timezone=True)), schema='prophet')
    # Publication already validated these artifacts against the release issue time.
    op.execute("""UPDATE prophet.forecast_artifact AS a
        SET issue_time=r.issue_time
        FROM prophet.forecast_release AS r
        WHERE a.run_id=r.run_id AND a.status='stored' AND r.artifact_names ? a.name""")


def downgrade():
    op.drop_column('forecast_artifact', 'issue_time', schema='prophet')
