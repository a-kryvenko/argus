"""Exercise the release scripts without publishing data or changing Git repositories."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ['dev build schema', 'dev test', 'dev build docs', 'dev build images']


@pytest.fixture
def deploy(tmp_path, monkeypatch):
    release = tmp_path / 'tools/release'
    release.mkdir(parents=True)
    for name in ('deploy', 'upload-bundle'):
        shutil.copy2(ROOT / 'tools/release' / name, release)
    plan = release / 'release-plan'
    plan.write_text('#!/bin/sh\necho test-bundle\n')
    plan.chmod(0o755)
    for name in ('demo', 'metrics', 'models'):
        directory = tmp_path / 'data' / name
        directory.mkdir(parents=True)
        (directory / 'example').write_text(name)

    log = tmp_path / 'commands'
    local_rsync = shutil.which('rsync')
    assert local_rsync, 'Release tests require rsync'
    monkeypatch.setenv('LOCAL_RSYNC', local_rsync)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('CHECK_LOG', str(log))
    for name in ('dev', 'git', 'rsync'):
        executable = tmp_path / name
        executable.write_text('''#!/bin/sh
command="${0##*/} $*"
if [ "${0##*/}" = rsync ] && [ "$#" = 4 ]; then
    for name in demo metrics models; do
        if [ "$3" = "$PWD/data/$name/" ] && [ "$4" = "$PWD/tmp/releases/test-bundle/data/$name/" ]; then
            exec "$LOCAL_RSYNC" "$@"
        fi
    done
fi
echo "$command" >> "$CHECK_LOG"
if [ "$command" = "$FAIL_CHECK" ]; then exit 17; fi
case "$command" in
    "git tag --sort=-v:refname") echo v1.2.3 ;;
    "git -C "*" status --porcelain") echo ' M example' ;;
    "git -C notebooks diff --cached --quiet") test "$CLEAN_INDEX" = 1 ;;
    "git -C "*" diff --cached --quiet") exit 1 ;;
    "rsync -avzh --mkpath "*) if [ "$FAIL_UPLOAD" = bundle ]; then exit 17; fi ;;
esac
''')
        executable.chmod(0o755)

    def run(*args, fail_check='', fail_upload='', clean_index=False):
        result = subprocess.run(
            [release / 'deploy', *args], cwd=tmp_path,
            env={**os.environ, 'FAIL_CHECK': fail_check, 'FAIL_UPLOAD': fail_upload,
                 'CLEAN_INDEX': str(int(clean_index))},
            capture_output=True, text=True, check=False,
        )
        return result, log.read_text().splitlines() if log.exists() else []

    return run


@pytest.mark.parametrize('failure', ['', *CHECKS])
def test_checks_gate_release_and_tests_only_never_publishes(deploy, failure):
    args = ['patch', '-m', 'Release'] if failure else []
    result, commands = deploy(*args, fail_check=failure)
    assert result.returncode == (17 if failure else 0), result.stderr
    assert commands == (CHECKS[:CHECKS.index(failure) + 1] if failure else CHECKS)


@pytest.mark.parametrize('args', [
    ['-t'], ['patch'], ['minor'], ['major'], ['-m'], ['invalid'], ['--', 'unexpected'],
])
def test_invalid_arguments_fail_before_checks(deploy, args):
    result, commands = deploy(*args)
    assert result.returncode == 1
    assert 'Usage:' in result.stderr
    assert not commands


@pytest.mark.parametrize('bump,tag,maintenance', [
    (None, None, False), ('patch', 'v1.2.4', False), ('patch', 'v1.2.4', True),
    ('minor', 'v1.3.0', True), ('major', 'v2.0.0', False),
])
@pytest.mark.parametrize('clean_index', [False, True])
def test_commit_and_release_modes(deploy, tmp_path, bump, tag, maintenance, clean_index):
    args = ([bump] if bump else []) + ['-m', 'Release message']
    if maintenance:
        args.append('--maintenance')
    result, commands = deploy(*args, clean_index=clean_index)
    assert result.returncode == 0, result.stderr
    assert commands[:len(CHECKS)] == CHECKS
    for repo in ('notebooks', 'packages/forecast-core', 'packages/intelligence-core', '.'):
        assert (f'git -C {repo} commit -m Release message' in commands) == (repo != 'notebooks' or not clean_index)
        assert f'git -C {repo} push origin HEAD' in commands

    uploads = [command for command in commands if command.startswith('rsync ')]
    if not tag:
        assert not uploads
        assert not any(command.startswith(('git tag', 'git push origin v')) for command in commands)
        return

    releases = tmp_path / 'tmp/releases'
    bundle = releases / 'test-bundle'
    for name in ('demo', 'metrics', 'models'):
        assert (bundle / 'data' / name / 'example').read_text() == name
    assert (bundle / '.release').read_text() == f'MAINTENANCE={str(maintenance).lower()}\n'
    assert uploads == [f'rsync -avzh --mkpath {bundle}/ argus:/var/www/releases/test-bundle/']
    assert commands[-2:] == [f'git tag -a {tag} -m Release message', f'git push origin {tag}']


def test_upload_failure_prevents_release_tag(deploy):
    result, commands = deploy('patch', '-m', 'Release', fail_upload='bundle')
    assert result.returncode == 17, result.stderr
    assert commands[-1].endswith('argus:/var/www/releases/test-bundle/')
    assert not any(command.startswith(('git tag -a ', 'git push origin v')) for command in commands)
