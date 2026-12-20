"""Database lifecycle and Alembic routing through ./argus."""
import pytest


@pytest.mark.parametrize('action,expected', [
    ('up', ['up', '-d', '--no-deps', '--wait', 'postgres']),
    ('down', ['stop', 'postgres']),
])
def test_database_lifecycle(cli, action, expected):
    _, _, run = cli
    result, calls = run('db', action)
    assert result.returncode == 0, result.stderr
    call, = calls
    assert call[-len(expected):] == expected


@pytest.mark.parametrize('fail', [False, True])
def test_all_migrations_are_sequential_and_stop_on_failure(cli, fail):
    _, _, run = cli
    result, calls = run('db', 'migrate', fail_service='clio-worker' if fail else '')
    assert result.returncode == (7 if fail else 0), result.stderr
    services = ['dashboard-worker', 'clio-worker']
    if not fail:
        services.extend(['prophet-worker', 'intelligence-worker'])
    assert [call[call.index('run'):] for call in calls] == [
        ['run', '--rm', '--no-deps', service, 'alembic', 'upgrade', 'head'] for service in services
    ]


@pytest.mark.parametrize('service', ['dashboard-worker', 'clio-worker', 'prophet-worker', 'intelligence-worker'])
def test_specific_migration_uses_domain_service(cli, service):
    _, _, run = cli
    result, calls = run('db', 'migrate', service)
    assert result.returncode == 0, result.stderr
    call, = calls
    assert call[call.index('run'):] == ['run', '--rm', '--no-deps', service, 'alembic', 'upgrade', 'head']


def test_create_migration_is_dev_only_and_preserves_message(cli):
    mode, _, run = cli
    args = ['revision', '-m', 'add run metadata', '--autogenerate']
    result, calls = run('db', 'migration', 'clio-worker', *args)
    if mode == 'prod':
        assert result.returncode == 2
        assert not calls
        return
    assert result.returncode == 0, result.stderr
    call, = calls
    assert call[call.index('run'):] == ['run', '--rm', '--no-deps', 'clio-worker', 'alembic', *args]
