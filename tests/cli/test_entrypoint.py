"""Public command routing in development and production."""
import pytest


def test_compose_uses_environment_files_in_precedence_order(cli):
    mode, root, run = cli
    result, calls = run('compose', 'logs', '--tail', '20', 'prophet-worker')
    assert result.returncode == 0, result.stderr
    assert calls == [[
        'compose', '--project-directory', str(root),
        '-f', str(root / '.infra/docker-compose.yml'),
        '-f', str(root / f'.infra/docker-compose.{mode}.yml'),
        '--env-file', str(root / '.env'),
        '--env-file', str(root / '.env.local'),
        '--env-file', str(root / '.env.release'),
        'logs', '--tail', '20', 'prophet-worker',
    ]]


@pytest.mark.parametrize('app', ['dashboard', 'clio', 'prophet', 'intelligence'])
def test_service_arguments_pass_through_to_worker(cli, app):
    _, _, run = cli
    args = ['command', '--option', 'value with spaces']
    result, calls = run(app, *args)
    assert result.returncode == 0, result.stderr
    call, = calls
    assert call[call.index('run'):] == ['run', '--rm', '--no-deps', f'{app}-worker', app, *args]


@pytest.mark.parametrize('args', [('unknown',), ('api', 'user'), ('db', 'unknown'), ('db', 'migration')])
def test_invalid_commands_have_no_side_effects(cli, args):
    _, _, run = cli
    result, calls = run(*args)
    assert result.returncode == 2
    assert not calls


def test_backend_exit_status_is_preserved(cli):
    _, _, run = cli
    result, calls = run('prophet', 'summary', fail_service='prophet-worker')
    assert result.returncode == 7
    assert len(calls) == 1


def test_dev_commands_are_local_only(cli):
    mode, _, run = cli
    result, calls = run('dev', 'help')
    assert result.returncode == (0 if mode == 'dev' else 2)
    assert ('./dev' in result.stdout) == (mode == 'dev')
    assert not calls
