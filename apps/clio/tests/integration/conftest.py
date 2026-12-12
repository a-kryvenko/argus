import shutil

import httpx
import pytest

from tests.support.clio import clio_server


@pytest.fixture
def file_api(file_database, database, tmp_path):
    if shutil.which('go') is None:
        pytest.skip('Go is required')
    _, _, environment = database
    with (
        clio_server(tmp_path, {**environment, 'OBSERVATIONS_SERVICE_TOKEN': 'test-token'}) as url,
        httpx.Client(base_url=url, headers={'Authorization': 'Bearer test-token'}, trust_env=False) as client,
    ):
        yield client
