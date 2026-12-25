"""Index the latest release of each product."""
from alembic import op

revision = '20261225_release_issue_index'
down_revision = '20261213_artifact_s3_only'
branch_labels = None
depends_on = None


def upgrade():
    op.create_index('ix_forecast_release_product_issue_time', 'forecast_release',
                    ['product', 'issue_time'], schema='prophet')


def downgrade():
    op.drop_index('ix_forecast_release_product_issue_time', table_name='forecast_release', schema='prophet')
