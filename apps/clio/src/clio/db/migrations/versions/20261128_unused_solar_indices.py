"""Remove unused columns from normalized observation storage."""

import sqlalchemy as sa
from alembic import op

revision = '20261128_unused_solar_indices'
down_revision = '20261127_split_file_observations'
branch_labels = None
depends_on = None

COLUMNS = ('s10', 'm10', 'y10')


def upgrade():
    op.execute('LOCK TABLE clio.normalized_observation IN ACCESS EXCLUSIVE MODE')
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM clio.normalized_observation
                       WHERE s10 IS NOT NULL OR m10 IS NOT NULL OR y10 IS NOT NULL) THEN
                RAISE EXCEPTION 'Cannot remove populated solar index columns';
            END IF;
        END; $$
    """)
    for column in COLUMNS:
        op.drop_column('normalized_observation', column, schema='clio')


def downgrade():
    for column in COLUMNS:
        op.add_column('normalized_observation', sa.Column(column, sa.Double()), schema='clio')
