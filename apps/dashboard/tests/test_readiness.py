import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from dashboard.routers import healthcheck
from fastapi import HTTPException


@pytest.mark.parametrize('available', [True, False])
def test_readiness_checks_storage_and_returns_503_on_failure(monkeypatch, available):
    db = MagicMock()
    db.execute = AsyncMock(side_effect=None if available else RuntimeError('database password must not leak'))
    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=db)
    context.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(healthcheck, 'get_db_session', lambda: context)
    if available:
        assert asyncio.run(healthcheck.ready()) == {'service': 'dashboard', 'status': 'ok'}
    else:
        with pytest.raises(HTTPException) as result:
            asyncio.run(healthcheck.ready())
        assert result.value.status_code == 503
        assert 'password' not in result.value.detail
    statement = str(db.execute.call_args.args[0])
    for table in ('dashboard_user', 'dashboard_group', 'dashboard_membership',
                  'dashboard_session', 'dashboard_login_attempt', 'dashboard_email_token',
                  'notification_email', 'notification_device'):
        assert table in statement
