"""Exercise the installed blue/green script with disposable Compose services."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(os.getenv('TEST_ROLLING_DOCKER') != '1', reason='Set TEST_ROLLING_DOCKER=1')


@pytest.fixture
def rollout(tmp_path, monkeypatch):
    infra = tmp_path / '.infra'
    infra.mkdir()
    shutil.copy2(ROOT / 'argus', tmp_path)
    shutil.copy2(ROOT / '.infra/blue-green-services.sh', infra)
    (tmp_path / '.argus-mode').write_text('prod\n')
    (infra / 'docker-compose.prod.yml').write_text('{}')
    project = 'argus-roll-' + uuid4().hex[:12]
    # The installed script queries deployment labels globally. Restrict its
    # discovery to this test project even when a local stack is running.
    monkeypatch.setenv('REAL_DOCKER', shutil.which('docker'))
    monkeypatch.setenv('COMPOSE_PROJECT_NAME', project)
    docker = tmp_path / 'docker'
    docker.write_text('''#!/bin/sh
if [ "$1" = ps ]; then
    set -- "$@" --filter "label=com.docker.compose.project=$COMPOSE_PROJECT_NAME"
fi
exec "$REAL_DOCKER" "$@"
''')
    docker.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])

    services = {}
    for filename in ('docker-compose.yml', 'docker-compose.prod.yml'):
        definitions = yaml.safe_load((ROOT / '.infra' / filename).read_text())['services']
        for name, spec in definitions.items():
            if 'deployment.color' not in spec.get('labels', {}):
                continue
            services[name] = {
                'image': 'nginx:alpine', 'labels': spec['labels'], 'command': ['sleep', '300'],
            }
    # Only the frontend changes image. All other services must stay blue.
    for color, image in [('blue', 'nginx:alpine'), ('green', 'nginx:stable-alpine')]:
        config = tmp_path / f'{color}.conf'
        config.write_text(f'server {{ listen 3000; return 200 "{color}"; }}')
        service = services[f'frontend-{color}']
        del service['command']
        service.update(image=image, volumes=[f'{config}:/etc/nginx/conf.d/default.conf:ro'])

    for proxy in ('nginx-front', 'nginx-back'):
        source = ROOT / '.infra/.docker' / proxy / 'upstreams'
        shutil.copytree(source, infra / '.docker' / proxy / 'upstreams', ignore=shutil.ignore_patterns('active.conf'))
    front = infra / '.docker/nginx-front'
    source = ROOT / '.infra/.docker/nginx-front'
    services['nginx-front'] = {
        'image': 'nginx:alpine', 'ports': ['127.0.0.1::80'], 'environment': {'APP_NAME': 'argus.test'},
        'volumes': [
            f'{source}/templates:/etc/nginx/templates:ro',
            f'{source}/include/app.conf:/etc/nginx/include/active.conf:ro',
            f'{front}/upstreams:/etc/nginx/upstreams:ro',
        ],
        'tmpfs': ['/var/www/log'],
    }
    (infra / 'docker-compose.yml').write_text(json.dumps({'name': project, 'services': services}))

    def compose(*args):
        return subprocess.check_output([tmp_path / 'argus', 'compose', *args], text=True, timeout=90).strip()

    switch = infra / 'blue-green-services.sh'
    try:
        subprocess.run([switch, 'up'], check=True, timeout=90)
        compose('up', '-d', '--wait', 'nginx-front')
        address = compose('port', 'nginx-front', '80')
        yield switch, compose, address, front / 'upstreams/frontend'
    finally:
        compose('down', '--timeout', '1', '--volumes')


def wait_for_frontend(address, color):
    opener = build_opener(ProxyHandler({}))
    request = Request(f'http://{address}/', headers={'Host': 'argus.test'})
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with opener.open(request, timeout=2) as response:
                if response.read().decode() == color:
                    return
        except (URLError, ConnectionError):
            pass
        time.sleep(0.1)
    pytest.fail(f'Frontend did not serve {color}')


@pytest.mark.parametrize('bad_config', [False, True])
def test_frontend_switch_reloads_proxy_or_rolls_back(rollout, bad_config):
    switch, compose, address, upstream = rollout
    wait_for_frontend(address, 'blue')
    proxy = compose('ps', '-q', 'nginx-front')
    if bad_config:
        (upstream / 'green.conf').write_text('invalid directive;')
    result = subprocess.run([switch, 'switch'], capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == (1 if bad_config else 0), result.stderr
    if bad_config:
        assert 'Failed to switch frontend' in result.stdout
    color = 'blue' if bad_config else 'green'
    assert (upstream / 'active.conf').readlink() == Path(f'{color}.conf')
    assert compose('ps', '-q', 'nginx-front') == proxy
    running = set(compose('ps', '--status', 'running', '--services').splitlines())
    assert running == {'nginx-front', 'clio-api-blue', 'prophet-api-blue', 'intelligence-api-blue',
                       'dashboard-blue', 'public-api-blue', f'frontend-{color}'}
    wait_for_frontend(address, color)
