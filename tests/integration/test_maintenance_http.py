"""Check the maintenance configuration selected by ./argus maintenance."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv('TEST_MAINTENANCE_DOCKER') != '1',
                                reason='Set TEST_MAINTENANCE_DOCKER=1')


@pytest.mark.parametrize('edge', ['maintenance'], indirect=True)
def test_maintenance_page_returns_503_for_all_paths_and_methods(edge):
    for method in ('GET', 'POST', 'HEAD'):
        for path in ('/', '/api/v1/observations', '/_next/static/test.js', '/maintenance.html'):
            status, headers, body = edge(path, method=method)
            assert status == 503, (method, path, status)
            assert headers['Retry-After'] == '60'
            assert headers['Cache-Control'] == 'no-store'
            if method != 'HEAD':
                assert b"We'll be back soon" in body
