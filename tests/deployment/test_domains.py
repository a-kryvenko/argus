"""Deployment must not hand administrator or migration credentials to runtimes."""
from pathlib import Path

import pytest

from .compose import load_compose

ROOT = Path(__file__).resolve().parents[2]


def test_domain_credentials_are_scoped_for_services_and_slots():
    services = load_compose('.deploy/docker-compose.yml')['services']
    domains = {'api': ['api'], 'clio': ['clio', 'clio-worker'],
               'prophet': ['prophet', 'prophet-worker', 'prophet-api'], 'intelligence': ['intelligence', 'intelligence-api']}
    for domain, names in domains.items():
        slots = [slot for name in names for slot in (name + '-blue', name + '-green') if slot in services]
        for name in [*names, *slots]:
            service = services[name]
            assert 'env_file' not in service
            environment = service['environment']
            database_keys = {key for key in environment if '_DB_' in key or key.startswith('DB_') or 'DATABASE' in key}
            expected = {domain.upper() + '_DB_' + field for field in ('HOST', 'PORT', 'NAME', 'USER', 'PASSWORD')}
            assert database_keys == expected, name
            for key in expected:
                assert environment[key].startswith('${' + key + ':'), name
            assert all(
                environment[key] == services[domain]['environment'][key] for key in expected)
    assert not any(name.endswith('-migrate') for name in services)
    assert 'db-provision' not in services
    assert 'db-bootstrap' not in services and 'intelligence-provision' not in services
    assert services['api']['environment']['OBSERVATIONS_URL'] == 'http://observations-router:8101'
    assert services['prophet']['environment']['OBSERVATIONS_URL'] == 'http://observations-router:8101'
    assert services['clio-worker']['command'][2] == 'clio.scheduler.worker'
    assert not {'solar-wind', 'geomagnetic', 'clio-refresh', 'clio-aggregate'} & services.keys()


def test_static_crontab_only_bootstraps_proxy():
    lines = [line for line in (ROOT / '.deploy/cronjobs.txt').read_text().splitlines()
             if line and not line.startswith('#')]
    assert len(lines) == 1
    assert lines[0].startswith('@reboot') and 'nginx-proxy-up.sh' in lines[0]


def test_forecast_read_service_is_internal_and_requires_token():
    services = load_compose('.deploy/docker-compose.yml')['services']
    reader = services['prophet-api']
    assert 'ports' not in reader
    assert set(reader['networks']) == {'backend', 'forecasts'}
    assert './data/prophet:/var/www/data/prophet:ro' in reader['volumes']
    assert reader['environment']['FORECASTS_SERVICE_TOKEN'].startswith('${FORECASTS_SERVICE_TOKEN:?')
    assert reader['image'] != services['prophet-worker']['image']
    assert reader['healthcheck']['test'][1] == 'wget'
    assert not any(key.startswith('OBSERVATIONS_') for key in reader['environment'])
    for key in ('S3_ACCESS_KEY_ID', 'S3_SECRET_ACCESS_KEY'):
        assert reader['environment'][key] == services['proswin']['environment'][key]
        assert reader['environment'][key] != services['prophet-worker']['environment'][key]
    assert services['api']['environment']['FORECASTS_URL'] == 'http://forecasts-router:8102'


def test_intelligence_credentials_and_networks_are_scoped():
    services = load_compose('.deploy/docker-compose.yml')['services']
    runtime = services['intelligence']
    assert 'profiles' not in runtime
    assert runtime['command'][:2] == ['intelligence', 'worker']
    assert set(runtime['networks']) == {'backend', 'forecasts'}
    assert set(runtime['environment']) == {'INTELLIGENCE_DB_' + field for field in ('HOST', 'PORT', 'NAME', 'USER', 'PASSWORD')} | {'FORECASTS_URL', 'FORECASTS_SERVICE_TOKEN', 'ARGUS_WORKDIR', 'INTELLIGENCE_EXPERIMENTAL_DRAG_MONITOR', 'INTELLIGENCE_SERVICE_TOKEN'}
    assert runtime['environment']['ARGUS_WORKDIR'] == '/var/www'
    assert runtime['environment']['INTELLIGENCE_EXPERIMENTAL_DRAG_MONITOR'] == '${INTELLIGENCE_EXPERIMENTAL_DRAG_MONITOR:-false}'
    assert runtime['volumes'] == ['./configs:/var/www/configs:ro']
    assert not any(key in runtime for key in ('ports', 'env_file'))
    for name, service in services.items():
        if not name.startswith('intelligence'):
            assert not any(key.startswith('INTELLIGENCE_DB_') for key in service.get('environment', {})), name


def test_impact_service_is_internal_and_has_scoped_database_credentials():
    services = load_compose('.deploy/docker-compose.yml')['services']
    runtime = services['intelligence-api']
    assert runtime['command'] == ['intelligence', 'serve']
    assert 'ports' not in runtime
    assert set(runtime['networks']) == {'backend', 'forecasts', 'impacts'}
    assert set(runtime['environment']) == {'INTELLIGENCE_DB_' + field for field in ('HOST', 'PORT', 'NAME', 'USER', 'PASSWORD')} | {'ARGUS_WORKDIR', 'FORECASTS_URL', 'FORECASTS_SERVICE_TOKEN', 'INTELLIGENCE_SERVICE_TOKEN', 'INTELLIGENCE_EXPERIMENTAL_DRAG_MONITOR'}
    assert runtime['environment']['ARGUS_WORKDIR'] == '/var/www'
    assert runtime['volumes'] == ['./configs:/var/www/configs:ro']
    assert 'env_file' not in runtime
    assert services['api']['environment']['INTELLIGENCE_URL'] == 'http://impacts-router:8103'
    assert runtime['environment']['INTELLIGENCE_SERVICE_TOKEN'] == services['api']['environment']['INTELLIGENCE_SERVICE_TOKEN']


@pytest.mark.parametrize('filename', ['docker-compose.dev.yml', '.deploy/docker-compose.yml'])
def test_runtime_storage_credentials_and_startup_boundaries(filename):
    services = load_compose(filename)['services']
    owners = {'clio': 'CLIO', 'prophet': 'PROPHET',
              'prophet-api': 'PROPHET', 'intelligence': 'INTELLIGENCE',
              'intelligence-api': 'INTELLIGENCE', 'api': 'API'}
    allowed_data = {
        'clio': {},
        'prophet': {'models': True, 'prophet': False, 'demo': False},
        'proswin': {'models': True, 'prophet': False},
        'prophet-api': {'prophet': True, 'metrics': True}, 'intelligence': {}, 'intelligence-api': {},
        'api': {}, 'public-api': {},
    }
    for name, allowed in allowed_data.items():
        service = services[name]
        actual = {}
        for mount in service.get('volumes', []):
            parts = mount.split(':')
            target = parts[1]
            assert target != '/var/www/data', (filename, name, mount)
            if target.startswith('/var/www/data/'):
                actual[target.removeprefix('/var/www/data/')] = len(parts) == 3 and parts[2] == 'ro'
        assert actual == allowed, (filename, name, actual)
        for dependency, settings in service.get('depends_on', {}).items():
            if dependency not in {'postgres', 'redis', 'storage'}:
                assert settings['condition'] == 'service_started', (filename, name, dependency)
        if name in owners:
            environment = service['environment']
            db_keys = {key for key in environment if '_DB_' in key}
            assert db_keys and all(key.startswith(owners[name] + '_DB_') for key in db_keys)
            assert not {'DB_USER', 'DB_PASSWORD'} & environment.keys()
            assert service['depends_on']['postgres']['condition'] == 'service_healthy'
    for name in ('api', 'intelligence-api'):
        assert services[name]['environment']['INTELLIGENCE_SERVICE_TOKEN'] == (
            '${INTELLIGENCE_SERVICE_TOKEN:?INTELLIGENCE_SERVICE_TOKEN is required}')
    assert not any('_DB_' in key for key in services['public-api']['environment'])




def test_scheduler_workers_and_manual_prophet_commands_are_separate():
    for filename in ('docker-compose.dev.yml', '.deploy/docker-compose.yml'):
        services = load_compose(filename)['services']
        service = services['prophet']
        assert service['profiles'] == ['commands']
        assert service['restart'] == 'no'
        assert service['command'] == ['prophet', '--help']
        worker = services['prophet-worker']
        assert not worker.get('profiles')
        assert worker['environment'] == service['environment']
        assert worker['volumes'] == service['volumes']
        assert worker['command'][2] == 'prophet.scheduler'
        for name in ('prophet-worker', 'intelligence'):
            worker = services[name]
            assert worker['command'][-2] == '--heartbeat-file'
            assert worker['healthcheck']['test'][-2:] == ['common.scheduler', worker['command'][-1]]


@pytest.mark.parametrize('filename', ['docker-compose.dev.yml', '.deploy/docker-compose.yml'])
def test_api_status_does_not_require_a_worker_or_traffic_log(filename):
    services = load_compose(filename)['services']
    assert 'api-worker' not in services
    assert 'MONITORING_TRAFFIC_LOG' not in services['api']['environment']


@pytest.mark.parametrize('filename', ['docker-compose.dev.yml', '.deploy/docker-compose.yml'])
def test_forecast_write_mode_is_scoped_to_prophet_jobs(filename):
    services = load_compose(filename)['services']
    for service in ('prophet', 'prophet-worker'):
        assert services[service]['environment']['PROPHET_ARTIFACT_STORAGE'] == '${PROPHET_ARTIFACT_STORAGE:-}'
    assert 'PROPHET_ARTIFACT_STORAGE' not in services['prophet-api']['environment']


def test_observation_storage_uses_s3_in_both_environments():
    for filename in ('docker-compose.dev.yml', '.deploy/docker-compose.yml'):
        services = load_compose(filename)['services']
        assert not {'minio', 'minio-init'} & services.keys()
        clio = services['clio']
        assert clio['environment']['S3_PUBLIC_BASE_URL']
        assert {key for key in clio['environment'] if key.startswith('S3_')} == {'S3_PUBLIC_BASE_URL', 'S3_PUBLIC_BUCKET'}
        assert clio['healthcheck']['test'][1] == 'wget'
        assert clio['image'] != services['clio-worker']['image']
        for name in ('clio-worker', 'prophet', 'prophet-worker', 'proswin'):
            assert 'DATA_STORAGE' not in services[name]['environment']
            assert services[name]['environment']['S3_ENDPOINT_URL']
    dev = load_compose('docker-compose.dev.yml')
    storage = dev['services']['storage']
    assert storage['image'] == 'chrislusf/seaweedfs:4.52'
    assert '-bucket=argus-private,argus-public' in storage['command']
    assert 'seaweed-data:/data' in storage['volumes']
    assert all(port.startswith('127.0.0.1:') for port in storage['ports'])
    assert dev['services']['clio']['build']['dockerfile'] == '.docker/clio-api.Dockerfile'
    assert dev['services']['prophet-api']['build']['dockerfile'] == '.docker/prophet-api.Dockerfile'
    assert dev['services']['clio-worker']['build']['dockerfile'] == '.docker/clio.Dockerfile'
    assert 'storage' not in dev['services']['clio']['depends_on']
    assert dev['services']['clio-worker']['environment']['S3_ACCESS_KEY_ID'] == dev['services']['prophet']['environment']['S3_ACCESS_KEY_ID']
    for name in ('clio-worker', 'prophet', 'prophet-worker', 'proswin'):
        assert dev['services'][name]['depends_on']['storage']['condition'] == 'service_healthy'
    assert 'storage' not in dev['services']['prophet-api']['depends_on']
    assert dev['services']['prophet-api']['environment']['S3_ACCESS_KEY_ID'] == dev['services']['proswin']['environment']['S3_ACCESS_KEY_ID']
    assert 'storage' not in load_compose('.deploy/docker-compose.yml')['services']


def test_production_defines_static_isolated_http_colors():
    config = load_compose('.deploy/docker-compose.yml')
    services = config['services']
    for name in ('clio', 'prophet-api', 'intelligence-api', 'api', 'frontend'):
        template = services[name]
        assert template['profiles'] == ['templates']
        for color in ('blue', 'green'):
            slot = services[f'{name}-{color}']
            assert slot['profiles'] == [color]
            assert slot['image'] == template['image']
            assert slot.get('command') == template.get('command')
            assert slot.get('volumes') == template.get('volumes')
            assert slot['environment'] == template['environment']
            assert 'container_name' not in slot
            assert not slot.get('depends_on')
            assert not any(key.startswith('DEPLOY_') for key in slot['environment'])
    assert set(services['internal-router']['networks']) == {'application', 'observations', 'forecasts', 'impacts'}
    assert services['internal-router']['volumes'] == ['./routes/internal:/etc/nginx/conf.d:ro']
