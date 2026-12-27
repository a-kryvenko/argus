"""Migrations are scoped to api; runtime and migrations share one database owner."""

from common.db.alembic import run_migrations
from common.db.session import get_database_url

from dashboard.db.base import Base
from dashboard.db.models import (
    dashboard,  # noqa: F401 - register tables in Base.metadata
    notifications,  # noqa: F401 - register tables in Base.metadata
)

run_migrations(
    'api',
    get_database_url('API'),
    Base.metadata
)