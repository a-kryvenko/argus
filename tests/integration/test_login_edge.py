"""Exercise the shipped nginx login policy with disposable HTTP upstreams.

TEST_NGINX_IMAGE=nginx:stable-alpine tests/runtime/.venv/bin/python -m pytest -q tests/integration/test_login_edge.py
"""
import json
import time

import pytest


@pytest.mark.parametrize('path', ['/api/ping', '/demo'])
def test_site_reuses_upstream_connections(edge, path):
    responses = [edge(path, method='GET') for _ in range(4)]
    assert all(status == 200 for status, _, _ in responses)
    ports = [headers['X-Test-Upstream-Port'] for _, headers, _ in responses]
    assert ports[0] is not None and len(set(ports)) == 1


def test_request_log_keeps_path_without_query_and_attributes_trusted_cloudflare_ip(edge):
    agent = 'Argus "monitoring" check'
    headers = {'User-Agent': agent, 'CF-Connecting-IP': '203.0.113.8'}
    assert edge('/api/traffic-check?token=secret-test', method='GET',
                client='172.71.123.190', headers=headers)[0] == 200
    assert edge('/xmlrpc.php', method='GET', client='198.51.100.5', headers=headers)[0] == 200
    assert edge('/robots.txt', method='GET', client='198.51.100.5')[0] == 200
    assert edge('/api/untrusted-traffic-check', method='GET', direct=True,
                headers={**headers, 'X-Forwarded-For': '172.71.123.190'})[0] == 200

    def read_requests():
        return [json.loads(line) for line in edge.access_log.read_text().splitlines()]

    for _ in range(50):
        requests = {row['path']: row for row in read_requests()}
        if '/api/untrusted-traffic-check' in requests:
            break
        time.sleep(.02)
    entry = requests['/api/traffic-check']
    assert entry['method'] == 'GET' and entry['status_class'] == '2xx'
    assert entry['surface'] == 'api' and entry['upstream'] == 'api-blue'
    assert entry['ip'] == '203.0.113.8' and entry['edge_ip'] == '172.71.123.190'
    assert entry['user_agent'] == agent
    assert float(entry['timestamp']) > 0 and float(entry['request_time']) >= 0
    assert 'secret-test' not in json.dumps(entry)
    assert requests['/xmlrpc.php']['traffic'] == 'probe'
    assert requests['/xmlrpc.php']['ip'] == '198.51.100.5'
    assert requests['/robots.txt']['surface'] == 'static'
    assert requests['/api/untrusted-traffic-check']['ip'] != '203.0.113.8'


def test_login_ip_limit_is_independent_and_returns_json(edge):
    for _ in range(10):
        assert edge()[0] == 200
    status, headers, body = edge()
    assert status == 429
    assert headers['Retry-After'] == '10'
    assert headers['Cache-Control'] == 'no-store'
    assert json.loads(body)['error']['code'] == 'RATE_LIMITED'
    assert edge(client='198.51.100.2')[0] == 200
    # Account-limit responses from the API must retain their own explanation.
    status, _, body = edge(client='198.51.100.2', headers={'X-Test-Account-Limit': '1'})
    assert status == 429
    assert json.loads(body)['error']['message'] == 'Account limit'


def test_normalized_login_paths_share_limit_but_other_requests_do_not(edge):
    paths = ['/api/v1/dashboard/login?attempt=1', '/api/v1/dashboard/login/', '/api/v1/dashboard/%6cogin']
    for i in range(10):
        assert edge(paths[i % len(paths)], client='198.51.100.3')[0] == 200
    for path in paths:
        assert edge(path, client='198.51.100.3')[0] == 429
    for _ in range(15):
        assert edge('/api/v1/dashboard/me', client='198.51.100.3', method='GET')[0] == 200
        assert edge('/api/v1/dashboard/logout', client='198.51.100.3')[0] == 200
        assert edge(client='198.51.100.3', method='GET')[0] == 200


def test_registration_shares_the_login_limit(edge):
    for path in ['login', 'register'] * 5:
        assert edge(f'/api/v1/dashboard/{path}', client='198.51.100.6')[0] == 200
    for path in ('login', 'register', 'register/'):
        assert edge(f'/api/v1/dashboard/{path}', client='198.51.100.6')[0] == 429


def test_visitors_behind_one_cloudflare_address_have_separate_limits(edge):
    def attempt(visitor):
        return edge(client='172.71.123.191', headers={'CF-Connecting-IP': visitor})[0]

    for _ in range(10):
        assert attempt('203.0.113.20') == 200
    assert attempt('203.0.113.20') == 429
    assert attempt('203.0.113.21') == 200


@pytest.mark.parametrize(('network', 'neighbour'), [
    ('2001:db8:1:2:{:x}::1', '2001:db8:1:3::1'),
    ('2001:DB8:1::{:x}', '2001:db8:2::1'),
])
def test_one_ipv6_network_shares_the_login_limit(edge, network, neighbour):
    def attempt(visitor):
        return edge(client='172.71.123.192', headers={'CF-Connecting-IP': visitor})[0]

    for number in range(1, 11):
        assert attempt(network.format(number)) == 200
    assert attempt(network.format(11)) == 429
    assert attempt(neighbour) == 200


def test_dashboard_receives_the_visitor_address(edge):
    forged = {'X-Real-IP': '203.0.113.9', 'CF-Connecting-IP': '203.0.113.8'}

    def received(**options):
        return edge('/api/v1/dashboard/me', method='GET', headers=forged, **options)[1]['X-Test-Real-IP']

    assert received(client='198.51.100.7') == '198.51.100.7'
    # Behind Cloudflare the visitor is in CF-Connecting-IP, trusted only from Cloudflare addresses.
    assert received(client='172.71.123.190') == '203.0.113.8'
    assert received(direct=True) not in forged.values()


def test_untrusted_clients_cannot_rotate_forwarded_headers_to_bypass_limit(edge):
    for i in range(11):
        status, _, _ = edge(direct=True, headers={'X-Forwarded-For': f'203.0.113.{i+1}',
                                                  'X-Real-IP': f'203.0.113.{i+1}'})
        assert status == (200 if i < 10 else 429)


def test_trusted_proxy_uses_actual_client_after_attacker_supplied_chain(edge):
    for i in range(11):
        # The edge appends the actual source after any caller-provided values.
        status, _, _ = edge(client=f'203.0.113.{i+1}, 198.51.100.4')
        assert status == (200 if i < 10 else 429)


@pytest.mark.parametrize('path', [
    '/_next/static/chunks/app/demo/%5B%5B...path%5D%5D/page-test.js?dpl=src-test',
    '/_next/static/chunks/app/demo/[[...path]]/page-test.js',
    '/demo?offset=72',
])
def test_catch_all_chunks_and_demo_are_not_blocked(edge, path):
    assert edge(path, method='GET')[0] == 200


@pytest.mark.parametrize('path', [
    '/assets/../private', '/assets/..', '/assets/..?download=1',
    '/assets/%2e%2e/private', '/assets/.%2e/private',
    '/assets%2f%2e%2e%2fprivate',
])
def test_parent_directory_segments_remain_blocked(edge, path):
    assert edge(path, method='GET')[0] == 403
