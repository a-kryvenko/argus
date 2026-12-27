from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from common.config import get_config


@pytest.fixture(autouse=True)
def without_local_settings(monkeypatch):
    """Keep the developer's .env.local from changing the results or sending real mail."""
    # Loads .env and .env.local once, so they cannot return the settings during a test.
    get_config()
    for name in ('DASHBOARD_ORIGINS', 'DASHBOARD_COOKIE_SECURE', 'TURNSTILE_SITE_KEY', 'TURNSTILE_SECRET_KEY',
                 'SMTP_HOST', 'SMTP_PORT', 'SMTP_TLS', 'SMTP_USER', 'SMTP_PASSWORD', 'MAIL_FROM', 'MAIL_REPLY_TO',
                 'VAPID_PRIVATE_KEY'):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def database_with_permissions():
    """Build a request database dependency whose signed-in user belongs to one group with these permissions."""
    def build(*permissions):
        async def session():
            yield SimpleNamespace(
                rollback=AsyncMock(),
                scalars=AsyncMock(return_value=Mock(all=Mock(return_value=[list(permissions)]))),
            )
        return session
    return build
