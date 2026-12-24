"""Keep only source-independent snapshot metadata."""
from alembic import op

revision = "20261223_generic_snapshots"
down_revision = "20261223_donki_originals"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        ALTER TABLE clio.raw_snapshots
            DROP COLUMN endpoint,
            DROP COLUMN request_start,
            DROP COLUMN request_end,
            DROP COLUMN record_count
    """)


def downgrade() -> None:
    # Old readers select only rows with an endpoint. Let the next successful
    # legacy poll populate all four fields together, including the actual count.
    op.execute("""
        ALTER TABLE clio.raw_snapshots
            ADD COLUMN endpoint varchar(32),
            ADD COLUMN request_start timestamptz,
            ADD COLUMN request_end timestamptz,
            ADD COLUMN record_count integer,
            ADD CONSTRAINT uq_raw_snapshots_endpoint UNIQUE (endpoint),
            ADD CONSTRAINT ck_raw_snapshots_record_count CHECK (record_count >= 0)
    """)
