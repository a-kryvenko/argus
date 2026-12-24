"""Drop tables replaced by raw_observations, observations and raw_snapshots."""

from alembic import op

revision = "20261225_drop_retired_tables"
down_revision = "20261224_hourly_files"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Early installations of 20261223_donki_originals already dropped the DONKI tables.
    op.execute("""
        DROP TABLE IF EXISTS
            clio.measurement, clio.normalized_observation,
            clio.solar_wind_event, clio.enlil_arrival, clio.donki_poll_status
    """)


def downgrade() -> None:
    raise RuntimeError("Retired observations and DONKI events can only be restored from a backup")
