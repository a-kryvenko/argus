"""Identify snapshots by source and content."""
from alembic import op

revision = "20261223_drop_snapshot_poll_id"
down_revision = "20261223_generic_snapshots"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_column("raw_snapshots", "poll_id", schema="clio")


def downgrade() -> None:
    # Rollback generates fresh IDs. Originals and their checksums remain unchanged.
    op.execute("""
        ALTER TABLE clio.raw_snapshots ADD COLUMN poll_id uuid NOT NULL UNIQUE DEFAULT gen_random_uuid()
    """)
    op.execute("ALTER TABLE clio.raw_snapshots ALTER COLUMN poll_id DROP DEFAULT")
