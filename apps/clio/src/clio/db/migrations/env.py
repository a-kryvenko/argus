"""Migrations are scoped to Clio; runtime and migrations share one database owner."""

from common.db.alembic import run_migrations
from common.db.session import get_database_url

from clio.db.base import Base

# Import models so Alembic can see their tables in Base.metadata.
from clio.db.models import (  # noqa: F401
    donki_poll_status,
    file,
    file_observation,
    measurement,
    normalized_observation,
    solar_wind_events,
)

run_migrations(
    'clio',
    get_database_url('CLIO'),
    Base.metadata
)
