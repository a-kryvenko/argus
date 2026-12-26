"""Isolated nginx front end with local upstreams."""
import os
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='module')
def edge(tmp_path_factory, request):
    maintenance = getattr(request, 'param', 'app') == 'maintenance'
    image = os.getenv('TEST_NGINX_IMAGE')
    if maintenance:
        image = image or 'nginx:alpine'
    if not image:
        pytest.skip('Set TEST_NGINX_IMAGE to run the disposable nginx integration checks')
    directory = tmp_path_factory.mktemp('login-edge')
    (directory / 'log').mkdir()
    nginx = ROOT / '.infra/.docker/nginx-front'
    template = (nginx / 'templates/http.conf.template').read_text()
    (directory / 'site.conf').write_text(template.replace('${APP_NAME}', 'dashboard.test'))
    active = nginx / 'include' / ('maintenance.conf' if maintenance else 'app.conf')
    for service, port in [('dashboard', 8104), ('public-api', 8104), ('frontend', 8105)]:
        upstream = directory / 'upstreams' / service
        upstream.mkdir(parents=True)
        (upstream / 'active.conf').write_text(f'server 127.0.0.1:{port};')
    # Port 8081 simulates the trusted edge on loopback. Port 80 is an untrusted
    # direct connection. Test-only headers never enter the shipped configuration.
    (directory / 'nginx.conf').write_text('''
events {}
http {
    include /test/site.conf;
    server {
        listen 8081;
        location / {
            proxy_pass http://127.0.0.1:80;
            proxy_set_header Host dashboard.test;
            proxy_set_header X-Forwarded-For $http_x_test_client;
        }
    }
    server {
        listen 8104;
        add_header X-Test-Upstream-Port $remote_port always;
        add_header X-Argus-Upstream api-blue always;
        add_header X-Test-Real-IP $http_x_real_ip always;
        default_type application/json;
        if ($http_x_test_account_limit) {
            return 429 '{"error":{"message":"Account limit"}}';
        }
        return 200 '{"upstream":true}';
    }
    server { listen 8105; add_header X-Test-Upstream-Port $remote_port always; return 200; }
}
''')
    name = 'argus-login-edge-' + uuid4().hex[:12]
    def docker(*args):
        return subprocess.run(['docker', *args], check=True, text=True, capture_output=True).stdout.strip()
    docker('run', '--rm', '-d', '--name', name,
           '-p', '127.0.0.1::80', '-p', '127.0.0.1::8081',
           '-v', f'{directory}:/test:ro',
           '-v', f'{active}:/etc/nginx/include/active.conf:ro',
           '-v', f'{directory / "upstreams"}:/etc/nginx/upstreams:ro',
           '-v', f'{nginx.parent / "maintenance/index.html"}:/usr/share/nginx/html/maintenance.html:ro',
           '-v', f'{directory / "log"}:/var/www/log',
           image, 'nginx', '-c', '/test/nginx.conf', '-g', 'daemon off;')
    try:
        ports = {port: docker('port', name, f'{port}/tcp').rsplit(':', 1)[1] for port in (80, 8081)}
        opener = build_opener(ProxyHandler({}))
        def send(path='/api/v1/dashboard/login', *, client='198.51.100.1', method='POST', direct=False, headers=None):
            port = ports[80 if direct else 8081]
            req = Request(f'http://127.0.0.1:{port}{path}', method=method,
                          headers={'Host': 'dashboard.test', 'X-Test-Client': client, **(headers or {})})
            try:
                response = opener.open(req, timeout=3)
            except HTTPError as exc:
                response = exc
            with response:
                return response.status, response.headers, response.read()
        for _ in range(50):
            try:
                if send('/api/ping', method='GET')[0] == (503 if maintenance else 200):
                    break
            except (URLError, ConnectionError):
                pass
            time.sleep(.1)
        else:
            pytest.fail(docker('logs', name))
        send.access_log = directory / 'log/requests.jsonl'
        yield send
    finally:
        docker('stop', name)
