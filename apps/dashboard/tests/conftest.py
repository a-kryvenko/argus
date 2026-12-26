from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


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
