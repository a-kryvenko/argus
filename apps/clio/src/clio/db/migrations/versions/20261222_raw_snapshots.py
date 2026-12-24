"""Keep the latest DONKI originals and their event references during cutover."""
import sqlalchemy as sa
from alembic import op

revision = "20261222_raw_snapshots"
down_revision = "20261128_unused_solar_indices"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.rename_table("donki_poll", "raw_snapshots", schema="clio")
    op.execute("ALTER TABLE clio.raw_snapshots RENAME sha256 TO checksum")
    op.execute("""
        ALTER TABLE clio.raw_snapshots
            ADD COLUMN source varchar(60),
            ADD COLUMN changed_at timestamptz,
            ADD CONSTRAINT uq_raw_snapshots_endpoint UNIQUE (endpoint)
    """)
    op.execute("""
        UPDATE clio.raw_snapshots SET changed_at = received_at,
            source = CASE WHEN endpoint = 'WSAEnlilSimulations' THEN 'nasa.donki.wsa.enlil'
                          ELSE 'nasa.donki.' || lower(endpoint) END
    """)
    # Installations without SQLAlchemy's naming convention use PostgreSQL defaults.
    op.execute("""
        ALTER TABLE clio.solar_wind_event
            DROP CONSTRAINT IF EXISTS fk_solar_wind_event_endpoint_donki_poll,
            DROP CONSTRAINT IF EXISTS solar_wind_event_endpoint_fkey
    """)
    op.execute("""
        ALTER TABLE clio.raw_snapshots
            DROP CONSTRAINT IF EXISTS pk_donki_poll,
            DROP CONSTRAINT IF EXISTS donki_poll_pkey
    """)
    op.execute("""
        ALTER TABLE clio.raw_snapshots
            ADD CONSTRAINT pk_raw_snapshots PRIMARY KEY (source),
            ALTER COLUMN changed_at SET NOT NULL,
            ALTER COLUMN endpoint DROP NOT NULL,
            ALTER COLUMN request_start DROP NOT NULL,
            ALTER COLUMN request_end DROP NOT NULL,
            ALTER COLUMN record_count DROP NOT NULL
    """)
    op.execute("""
        ALTER TABLE clio.solar_wind_event ADD CONSTRAINT fk_solar_wind_event_endpoint_raw_snapshots
        FOREIGN KEY (endpoint) REFERENCES clio.raw_snapshots(endpoint)
    """)
    op.execute("ALTER INDEX clio.ix_donki_poll_file_id RENAME TO ix_raw_snapshots_file_id")
    op.create_table(
        "raw_observations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metric", sa.String(30), nullable=False),
        sa.Column("value", sa.String(255), nullable=False),
        sa.Column("source", sa.String(60), nullable=False),
        sa.Column("quality", sa.String(10), nullable=False),
        sa.UniqueConstraint("observed_at", "metric", "source", "quality", name="uq_observation"),
        schema="clio",
    )
    op.create_index("ix_observed_at", "raw_observations", ["observed_at"], schema="clio")


def downgrade() -> None:
    op.execute("ALTER TABLE clio.solar_wind_event DROP CONSTRAINT fk_solar_wind_event_endpoint_raw_snapshots")
    op.execute("""
        ALTER TABLE clio.raw_snapshots
            DROP CONSTRAINT uq_raw_snapshots_endpoint,
            DROP CONSTRAINT pk_raw_snapshots,
            ADD CONSTRAINT pk_donki_poll PRIMARY KEY (endpoint),
            ALTER COLUMN request_start SET NOT NULL,
            ALTER COLUMN request_end SET NOT NULL,
            ALTER COLUMN record_count SET NOT NULL,
            DROP COLUMN source,
            DROP COLUMN changed_at
    """)
    op.execute("ALTER INDEX clio.ix_raw_snapshots_file_id RENAME TO ix_donki_poll_file_id")
    op.execute("ALTER TABLE clio.raw_snapshots RENAME checksum TO sha256")
    op.rename_table("raw_snapshots", "donki_poll", schema="clio")
    op.execute("""
        ALTER TABLE clio.solar_wind_event ADD CONSTRAINT fk_solar_wind_event_endpoint_donki_poll
        FOREIGN KEY (endpoint) REFERENCES clio.donki_poll(endpoint)
    """)
    op.drop_table("raw_observations", schema="clio")
