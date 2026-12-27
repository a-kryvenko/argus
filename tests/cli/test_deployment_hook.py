import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def server(tmp_path):
    hook = tmp_path / ".infra/deployment/hook"
    hook.parent.mkdir(parents=True)
    shutil.copy2(ROOT / ".infra/deployment/hook", hook)

    def run(version=None, *, fail="", maintenance=False):
        if version:
            bundle = tmp_path / "releases" / version
            (bundle / ".infra").mkdir(parents=True, exist_ok=True)
            (bundle / "configs").mkdir(exist_ok=True)
            (bundle / "configs/version").write_text(version)
            (bundle / ".env.release").write_text(version)
            # Equal sizes and timestamps must not hide a changed release.
            for path in (bundle / "configs/version", bundle / ".env.release"):
                os.utime(path, (1700000000, 1700000000))
            (bundle / ".release").write_text(f"MAINTENANCE={str(maintenance).lower()}\n")
            shutil.copy2(ROOT / "argus", bundle / "argus")
            switch = bundle / ".infra/blue-green-services.sh"
            switch.write_text('#!/bin/sh\nexec docker "$@"\n')
            switch.chmod(0o755)
            command = [sys.executable, hook]
        else:
            command = [tmp_path / "argus", "rollback"]

        log = tmp_path / "calls"
        log.write_text("")
        return subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=False,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
                 "RELEASE_ID": version or "", "MAINTENANCE": "false", "FAIL": fail},
        )

    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
version=$(cat .env.release)
echo "$version $*" >> calls
case "$version $*" in
    "A switch") if [ "$FAIL" = "both" ]; then exit 8; fi ;;
    "B switch") if [ "$FAIL" = "both" ] || [ "$FAIL" = "switch" ]; then exit 7; fi ;;
    "B "*"$FAIL"*) if [ -n "$FAIL" ]; then exit 7; fi ;;
esac
""")
    docker.chmod(0o755)
    result = run("A")
    assert result.returncode == 0, result.stderr
    return run


def test_manual_rollback_swaps_saved_releases(server, tmp_path):
    assert server().returncode != 0
    assert server("B").returncode == 0
    (tmp_path / "configs/new").touch()
    (tmp_path / ".env.local").write_text("APP_NAME=prod.example\n")
    (tmp_path / ".infra/active.conf").symlink_to("green.conf")
    for version in ("A", "B"):
        result = server()
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "configs/version").read_text() == version
        assert (tmp_path / ".env.release").read_text() == version
        assert not (tmp_path / "configs/new").exists()
        assert (tmp_path / ".env.local").read_text() == "APP_NAME=prod.example\n"
        assert (tmp_path / ".infra/active.conf").is_symlink()
        calls = (tmp_path / "calls").read_text().splitlines()
        assert len(calls) == 2
        assert calls[0] == f"{version} switch"
        assert "clio-worker" in calls[1]


@pytest.mark.parametrize("fail", ["pull", "upgrade head", "switch", "proswin"])
def test_failed_rollout_restores_live_and_returns_failure(server, tmp_path, fail):
    state = tmp_path / "releases/state.json"
    before = json.loads(state.read_text())
    result = server("B", fail=fail)
    assert result.returncode == 7, result.stderr
    assert json.loads(state.read_text()) == before
    assert (tmp_path / ".env.release").read_text() == "A"
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[-2] == "A switch"
    assert calls[-1].startswith("A ") and "proswin" in calls[-1]


def test_maintenance_failure_does_not_restart_old_services(server, tmp_path):
    state = tmp_path / "releases/state.json"
    before = state.read_text()
    result = server("B", fail="nginx-front", maintenance=True)
    assert result.returncode == 7, result.stderr
    assert state.read_text() == before
    assert "A switch" not in (tmp_path / "calls").read_text()


@pytest.mark.parametrize("fail", ["", "image prune"])
def test_deployment_prunes_images_once_before_pulling(server, tmp_path, fail):
    result = server("B", fail=fail)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls[0] == "B image prune -af"
    assert calls[1].endswith("pull")
    assert not any("image prune" in call for call in calls[1:])
    assert json.loads((tmp_path / "releases/state.json").read_text()) == {"live": "B", "previous": "A"}


def test_failed_recovery_reports_both_errors(server):
    result = server("B", fail="both")
    assert result.returncode == 7
    assert "Recovery failed" in result.stderr
    assert "exit status 8" in result.stderr
