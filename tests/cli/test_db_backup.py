import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SETTINGS = {
    "API_DB_NAME": "argus_api",
    "CLIO_DB_NAME": "argus_clio",
    "PROPHET_DB_NAME": "argus_prophet",
    "INTELLIGENCE_DB_NAME": "argus_intelligence",
    "S3_ENDPOINT_URL": "https://s3.example",
    "BACKUP_S3_ACCESS_KEY_ID": "key",
    "BACKUP_S3_SECRET_ACCESS_KEY": "secret",
}

# Uploads land in ./bucket. FAIL is "dump <database>" (after partial output) or "upload <database>".
DOCKER = """#!/usr/bin/env bash
case " $* " in
    *" config --environment "*) cat settings ;;
    *" exec -T postgres "*)
        echo "dump of ${!#}"
        [[ "dump ${!#}" != "$FAIL" ]] ;;
    *" db-backup copyto "*)
        directory=$(sed -E 's/.*--volume ([^:]+):.*/\\1/' <<< "$*")
        source="${@: -2:1}"
        [[ "upload $(basename "$source" .dump)" != "$FAIL" ]] || exit 1
        target="bucket/${!##backup:}"
        mkdir -p "$(dirname "$target")"
        cp "$directory/${source#/backup/}" "$target" ;;
    *) exit 9 ;;
esac
"""


@pytest.fixture
def backup(tmp_path):
    script = tmp_path / ".infra/deployment/db-backup.sh"
    script.parent.mkdir(parents=True)
    shutil.copy2(ROOT / ".infra/deployment/db-backup.sh", script)
    shutil.copy2(ROOT / "argus", tmp_path / "argus")
    docker = tmp_path / "bin/docker"
    docker.parent.mkdir()
    docker.write_text(DOCKER)
    docker.chmod(0o755)
    (tmp_path / "tmp").mkdir()

    def run(*, fail="", **overrides):
        settings = {**SETTINGS, **overrides}
        (tmp_path / "settings").write_text(
            "".join(f"{name}={value}\n" for name, value in settings.items())
        )
        result = subprocess.run(
            [tmp_path / "argus", "db", "backup"],
            cwd=tmp_path, capture_output=True, text=True, check=False,
            env={**os.environ, "PATH": f"{docker.parent}:{os.environ['PATH']}",
                 "TMPDIR": str(tmp_path / "tmp"), "FAIL": fail},
        )
        uploads = {
            path.parent.name: path
            for path in (tmp_path / "bucket/argus-backups").glob("*/*")
        }
        assert not list((tmp_path / "tmp").iterdir())
        return result, uploads

    return run


def test_uploads_each_database_under_its_own_prefix(backup):
    result, uploads = backup()

    assert result.returncode == 0, result.stderr
    assert set(uploads) == {"argus_api", "argus_clio", "argus_prophet", "argus_intelligence"}
    for database, path in uploads.items():
        assert path.read_text() == f"dump of {database}\n"
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d{6}Z\.dump", path.name)


@pytest.mark.parametrize("step", ["dump", "upload"])
def test_failed_database_is_not_uploaded_and_does_not_stop_the_others(backup, step):
    result, uploads = backup(fail=f"{step} argus_clio")

    assert result.returncode == 1
    assert "Failed argus_clio" in result.stderr
    assert set(uploads) == {"argus_api", "argus_prophet", "argus_intelligence"}


@pytest.mark.parametrize("name", ["BACKUP_S3_ACCESS_KEY_ID", "PROPHET_DB_NAME"])
def test_missing_setting_stops_before_any_upload(backup, name):
    result, uploads = backup(**{name: ""})

    assert result.returncode == 1
    assert f"{name} is required" in result.stderr
    assert not uploads
