"""Keep DONKI originals. Prophet derives events and arrivals on read."""
from alembic import op

revision = "20261223_donki_originals"
down_revision = "20261222_raw_snapshots"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Earlier revisions may have imported arrivals in this same transaction.
    op.execute("SET CONSTRAINTS ALL IMMEDIATE")
    # The retired tables stay for this release. Later revisions drop the
    # snapshot columns they reference, so only the foreign keys are removed.
    op.execute("ALTER TABLE clio.solar_wind_event DROP CONSTRAINT fk_solar_wind_event_endpoint_raw_snapshots")
    # Installations without SQLAlchemy's naming convention use PostgreSQL defaults.
    op.execute("""
        ALTER TABLE clio.enlil_arrival
            DROP CONSTRAINT IF EXISTS fk_enlil_arrival_cme_poll_id_donki_poll,
            DROP CONSTRAINT IF EXISTS enlil_arrival_cme_poll_id_fkey,
            DROP CONSTRAINT IF EXISTS fk_enlil_arrival_wsa_poll_id_donki_poll,
            DROP CONSTRAINT IF EXISTS enlil_arrival_wsa_poll_id_fkey
    """)


def downgrade() -> None:
    # NOT VALID keeps rows whose snapshot identifiers later revisions discarded.
    op.execute("""
        ALTER TABLE clio.solar_wind_event ADD CONSTRAINT fk_solar_wind_event_endpoint_raw_snapshots
        FOREIGN KEY (endpoint) REFERENCES clio.raw_snapshots(endpoint) NOT VALID
    """)
    op.execute("""
        ALTER TABLE clio.enlil_arrival
            ADD CONSTRAINT fk_enlil_arrival_cme_poll_id_donki_poll FOREIGN KEY (cme_poll_id)
                REFERENCES clio.raw_snapshots(poll_id) DEFERRABLE INITIALLY DEFERRED NOT VALID,
            ADD CONSTRAINT fk_enlil_arrival_wsa_poll_id_donki_poll FOREIGN KEY (wsa_poll_id)
                REFERENCES clio.raw_snapshots(poll_id) DEFERRABLE INITIALLY DEFERRED NOT VALID
    """)
