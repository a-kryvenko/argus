"""Exercise development check selection against real Git working trees."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WEB_FILE = 'apps/web/src/chart with spaces.tsx'
CATALOG = 'packages/clio-contracts/src/clio_contracts/observationcatalog/catalog.go'


def git(repo: Path, *args: str) -> None:
    subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True)


def check(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(repo / 'dev'), 'check', *args], cwd=repo, capture_output=True, text=True, check=False
    )


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    repo = tmp_path / 'project with spaces'
    repo.mkdir()
    shutil.copy2(ROOT / '.gitignore', repo / '.gitignore')
    shutil.copy2(ROOT / 'dev', repo / 'dev')
    shutil.copytree(
        ROOT / 'tools/dev', repo / 'tools/dev', ignore=shutil.ignore_patterns('__pycache__')
    )
    (repo / WEB_FILE).parent.mkdir(parents=True)
    (repo / WEB_FILE).write_text('export const chart = 1;\n')
    (repo / CATALOG).parent.mkdir(parents=True)
    (repo / CATALOG).write_text('package observationcatalog\n')
    git(repo, 'init', '--quiet', '--initial-branch=main')
    git(repo, 'config', 'user.email', 'test@example.org')
    git(repo, 'config', 'user.name', 'Test')
    git(repo, 'add', '.')
    git(repo, 'commit', '--quiet', '-m', 'Initial')

    pnpm = tmp_path / 'pnpm'
    pnpm.write_text('#!/bin/sh\necho "$@" >> "$PNPM_CALLS"\nexit 9\n')
    pnpm.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('PNPM_CALLS', str(tmp_path / 'calls'))
    return repo


def test_clean_checkout_has_no_checks(repo):
    result = check(repo)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()
    assert not (repo.parent / 'calls').exists()


@pytest.mark.parametrize('state', ['staged', 'unstaged', 'untracked'])
def test_web_explanation_covers_each_worktree_state_without_running_pnpm(repo, state):
    path = repo / WEB_FILE
    if state == 'untracked':
        path = path.with_name('another chart.tsx')
    path.write_text('export const chart = 2;\n')
    if state == 'staged':
        git(repo, 'add', str(path.relative_to(repo)))

    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    assert str(path.relative_to(repo)) in result.stdout
    assert 'lint' in result.stdout
    assert 'check-types' in result.stdout
    assert 'test:dashboard' not in result.stdout
    assert not (repo.parent / 'calls').exists()


def test_dashboard_page_selects_browser_checks(repo):
    page = repo / 'apps/web/src/app/dashboard/login/page.tsx'
    page.parent.mkdir(parents=True)
    page.touch()
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    assert 'pnpm --filter web test:dashboard' in result.stdout


def test_change_to_shared_catalog_includes_both_go_readers(repo):
    (repo / CATALOG).unlink()
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    for module in ('apps/clio/api-go', 'apps/api/api-go'):
        assert module in result.stdout


def test_rename_checks_both_owners(repo):
    dest = 'apps/api/api-go/chart.go'
    (repo / dest).parent.mkdir(parents=True)
    git(repo, 'mv', WEB_FILE, dest)
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    assert 'pnpm --filter web check-types' in result.stdout
    assert 'go -C apps/api/api-go test ./...' in result.stdout


def test_lint_uses_existing_changed_files_and_go_packages_before_tests(repo):
    module = repo / 'apps/api/api-go'
    for package in ('history', 'unchanged', 'removed'):
        (module / package).mkdir(parents=True)
        (module / package / 'reader.go').write_text(f'package {package}\n')
    (module / 'go.mod').write_text('module example.test/api\n\ngo 1.23\n')
    python_before = repo / 'tools/old name.py'
    python_before.write_text('value = 1\n')
    (repo / 'tools/unchanged.py').write_text('value = 1\n')
    git(repo, 'add', '.')
    git(repo, 'commit', '--quiet', '-m', 'Lint fixtures')

    git(repo, 'mv', 'tools/old name.py', 'tools/new name.py')
    (repo / WEB_FILE).with_name('new chart.tsx').touch()
    (module / 'history/reader.go').write_text('package history\nconst Days = 7\n')
    (module / 'removed/reader.go').unlink()

    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line.removeprefix('  $ ')) for line in result.stdout.splitlines()
                if line.startswith('  $ ')]
    ruff = next(command for command in commands if 'ruff' in command)
    assert 'check' in ruff
    assert [arg for arg in ruff if arg.endswith('.py')] == ['tools/new name.py']
    eslint = next(command for command in commands if 'pnpm' in command
                  and ('lint' in command or 'eslint' in command))
    assert [Path(arg).name for arg in eslint if arg.endswith('.tsx')] == ['new chart.tsx']
    vets = [command for command in commands if 'vet' in command]
    assert len(vets) == 1
    vet = vets[0]
    assert any(arg.endswith('history') for arg in vet)
    assert './...' not in vet
    unit_test = next(command for command in commands if 'test' in command)
    assert max(commands.index(linter) for linter in (ruff, vet, eslint)) < commands.index(unit_test)
    assert not (repo.parent / 'calls').exists()


def test_shared_forecast_catalog_checks_python_and_go_consumers(repo):
    catalog = repo / 'packages/common/src/common/publicforecast/catalog.json'
    catalog.parent.mkdir(parents=True)
    catalog.write_text('{}')
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    for module in ('packages/common/src/common/publicforecast', 'apps/prophet/api-go', 'apps/api/api-go'):
        assert f'go -C {module} test ./...' in result.stdout
    assert '--project packages/common' in result.stdout
    assert '--project apps/prophet' in result.stdout


@pytest.mark.parametrize(('path', 'projects', 'unrelated'), [
    ('apps/clio/src/clio/worker.py', ('apps/clio',), 'apps/api'),
    ('packages/forecast/src/forecast/model.py', ('packages/forecast', 'apps/prophet'), 'apps/clio'),
])
def test_python_source_checks_affected_projects_and_architecture(repo, path, projects, unrelated):
    source = repo / path
    source.parent.mkdir(parents=True)
    source.touch()
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    for project in projects:
        assert f'--project {project}' in result.stdout
        assert f'{project}/tests' in result.stdout
    assert '--project tests/runtime' in result.stdout
    assert 'tests/architecture/test_boundaries.py' in result.stdout
    assert f'--project {unrelated}' not in result.stdout


def test_change_to_one_python_test_runs_that_file(repo):
    test = repo / 'apps/clio/tests/test_worker.py'
    test.parent.mkdir(parents=True)
    test.touch()
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    commands = [line for line in result.stdout.splitlines() if ' -m pytest ' in line]
    assert len(commands) == 1
    assert '--project apps/clio' in commands[0]
    args = shlex.split(commands[0])
    assert 'apps/clio/tests/test_worker.py' in args
    assert 'apps/clio/tests' not in args


@pytest.mark.parametrize('service', ['api', 'clio', 'intelligence', 'prophet'])
@pytest.mark.parametrize('name', ['pyproject.toml', 'uv.lock'])
def test_service_dependencies_select_isolation_checks(repo, service, name):
    manifest = repo / 'apps' / service / name
    manifest.parent.mkdir(parents=True)
    manifest.touch()
    result = check(repo, '--explain')
    assert result.returncode == 0, result.stderr
    assert 'tests/architecture/test_isolation.py' in result.stdout


def test_success_summary_when_pytest_skips_all_tests(repo):
    test = repo / 'tests/integration/test_missing_resource.py'
    test.parent.mkdir(parents=True)
    test.write_text('import pytest\n\ndef test_missing_resource():\n    pytest.skip("fixture unavailable")\n')
    uv = repo.parent / 'uv'
    uv.write_text('#!/bin/sh\n'
                  'if [ "$1" = tool ]; then exit 0; fi\n'
                  f'exec {shlex.quote(sys.executable)} -m pytest -q {test.relative_to(repo)}\n')
    uv.chmod(0o755)
    result = check(repo)
    assert result.returncode == 0, result.stderr
    assert '1 skipped' in result.stdout
    assert result.stdout.splitlines()[-1] == 'All selected commands exited successfully.'


def test_base_includes_branch_and_local_work_but_excludes_base_only_changes(repo):
    git(repo, 'branch', 'feature')
    (repo / 'apps/prophet/api-go').mkdir(parents=True)
    (repo / 'apps/prophet/api-go/main.go').write_text('package main\n')
    git(repo, 'add', '.')
    git(repo, 'commit', '--quiet', '-m', 'Base change')
    git(repo, 'switch', '--quiet', 'feature')
    (repo / WEB_FILE).unlink()
    git(repo, 'commit', '--quiet', '-am', 'Branch change')
    (repo / 'apps/clio/api-go').mkdir(parents=True)
    (repo / 'apps/clio/api-go/local.go').write_text('package main\n')

    local = check(repo, '--explain')
    assert local.returncode == 0, local.stderr
    assert 'apps/clio/api-go' in local.stdout
    assert 'check-types' not in local.stdout

    result = check(repo, '--base', 'main', '--explain')
    assert result.returncode == 0, result.stderr
    assert 'check-types' in result.stdout
    assert 'apps/clio/api-go' in result.stdout
    assert 'apps/prophet/api-go' not in result.stdout


def test_web_command_failure_is_reported(repo):
    (repo / WEB_FILE).unlink()
    result = check(repo)
    assert result.returncode == 9
    assert (repo.parent / 'calls').read_text().strip()


def test_failed_web_lint_stops_before_types_and_tests(repo):
    (repo / WEB_FILE).write_text('export const chart = 2;\n')
    result = check(repo)
    assert result.returncode == 9, result.stderr
    calls = (repo.parent / 'calls').read_text().splitlines()
    assert len(calls) == 1
    assert 'lint' in calls[0]
    assert 'chart with spaces.tsx' in calls[0]
    assert 'check-types' not in result.stdout


def test_gofmt_findings_fail_check_without_editing_source_or_running_go(repo):
    source = repo / CATALOG
    unformatted = 'package observationcatalog\nconst X=1\n'
    source.write_text(unformatted)
    source.with_name('go.mod').write_text('module example.test/catalog\n\ngo 1.23\n')
    gofmt = repo.parent / 'gofmt'
    gofmt.write_text('#!/bin/sh\nfor path do case "$path" in *.go) echo "$path";; esac; done\n')
    gofmt.chmod(0o755)
    go = repo.parent / 'go'
    go.write_text('#!/bin/sh\necho "$@" >> "$PNPM_CALLS"\nexit 9\n')
    go.chmod(0o755)

    result = check(repo)
    assert result.returncode != 0
    assert 'gofmt' in result.stdout + result.stderr
    assert source.read_text() == unformatted
    assert not (repo.parent / 'calls').exists()
