"""Copy retained normalized hours into observations; the legacy table stays readable."""

from alembic import op

revision = "20261224_observation_history"
down_revision = "20261224_raw_spacecraft"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        INSERT INTO clio.observations (observed_at, metric, value)
        SELECT hourly.observed_at, sample.metric, sample.value
        FROM clio.normalized_observation AS hourly
        CROSS JOIN LATERAL (VALUES
            ('wind.basis', coalesce(hourly.wind_time_basis, 'legacy')),
            ('wind.bx', hourly.bx::text),
            ('wind.by', hourly.by::text),
            ('wind.bz', hourly.bz::text),
            ('wind.v', hourly.v::text),
            ('wind.n', hourly.n::text),
            ('wind.t', hourly.t::text),
            ('geo.kp', hourly.kp::text),
            ('geo.ap', hourly.ap::text),
            ('geo.dst', hourly.dst::text),
            ('solar.f107', hourly.f10_7::text)
        ) AS sample (metric, value)
        WHERE NOT EXISTS (
            -- An hour already aggregated from raw samples keeps its own wind.
            SELECT FROM clio.observations AS existing
            WHERE existing.observed_at = hourly.observed_at
              AND existing.metric LIKE 'wind.%' AND sample.metric LIKE 'wind.%'
        )
        ON CONFLICT (observed_at, metric) DO NOTHING
    """)


def downgrade() -> None:
    """The copied hours are indistinguishable from aggregated ones and remain valid."""
