"""Store SDO and GONG originals under raw metric names and reference them from hours."""

from alembic import op

revision = "20261224_hourly_files"
down_revision = "20261224_observation_history"
branch_labels = None
depends_on = None

NAMES = """(VALUES
    ('aia_094_nrt', 'sdo.aia.094.nrt'), ('aia_131_nrt', 'sdo.aia.131.nrt'),
    ('aia_171_nrt', 'sdo.aia.171.nrt'), ('aia_193_nrt', 'sdo.aia.193.nrt'),
    ('aia_211_nrt', 'sdo.aia.211.nrt'), ('aia_304_nrt', 'sdo.aia.304.nrt'),
    ('aia_335_nrt', 'sdo.aia.335.nrt'), ('aia_1600_nrt', 'sdo.aia.1600.nrt'),
    ('hmi_m_nrt', 'sdo.aia.hmi.nrt'), ('gong', 'gong.zqs')
) AS names (legacy, metric)"""


def upgrade() -> None:
    op.execute(f"""
        UPDATE clio.file_observation AS stored SET observation = names.metric
        FROM {NAMES} WHERE stored.observation = names.legacy
    """)
    # SDO exposures can start up to two minutes before their nominal hour.
    op.execute(f"""
        INSERT INTO clio.observations (observed_at, metric, value)
        SELECT DISTINCT ON (hour, stored.observation) hour, stored.observation, stored.file_id::text
        FROM clio.file_observation AS stored
        JOIN {NAMES} ON names.metric = stored.observation
        CROSS JOIN LATERAL (SELECT date_trunc('hour', stored.observed_at + CASE
            WHEN names.metric LIKE 'sdo.%' THEN interval '2 minutes' ELSE interval '0' END) AS hour) AS slot
        WHERE stored.state = 'ready' AND stored.file_id IS NOT NULL
        ORDER BY hour, stored.observation, stored.observed_at, stored.id
        ON CONFLICT (observed_at, metric) DO NOTHING
    """)


def downgrade() -> None:
    op.execute(f"""
        UPDATE clio.file_observation AS stored SET observation = names.legacy
        FROM {NAMES} WHERE stored.observation = names.metric
    """)
