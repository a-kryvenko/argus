"""Add hourly observations alongside legacy storage."""

import sqlalchemy as sa
from alembic import op

revision = "20261224_observations"
down_revision = "20261223_drop_snapshot_poll_id"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "observations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metric", sa.String(30), nullable=False),
        sa.Column("value", sa.String(64), nullable=False),
        sa.UniqueConstraint("observed_at", "metric", name="uq_observations_hour_metric"),
        schema="clio",
    )


def downgrade() -> None:
    op.drop_table("observations", schema="clio")
