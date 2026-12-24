"""Keep the measuring spacecraft with each raw observation."""

import sqlalchemy as sa
from alembic import op

revision = "20261224_raw_spacecraft"
down_revision = "20261224_observations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("raw_observations", sa.Column("spacecraft", sa.String(32)), schema="clio")
    op.create_index("ix_raw_observations_series", "raw_observations", ["metric", "source", "observed_at"], schema="clio")


def downgrade() -> None:
    op.drop_index("ix_raw_observations_series", "raw_observations", schema="clio")
    op.drop_column("raw_observations", "spacecraft", schema="clio")
