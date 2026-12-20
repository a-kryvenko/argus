"""Run the installed CLI against a recording Docker executable."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(params=['dev', 'prod'])
def cli(tmp_path, request, monkeypatch):
    root = tmp_path / 'installation with spaces'
    root.mkdir()
    shutil.copy2(ROOT / 'argus', root / 'argus')
    shutil.copy2(ROOT / 'dev', root / 'dev')
    (root / '.argus-mode').write_text(request.param + '\n')
    for name in ('.env', '.env.local', '.env.release'):
        (root / name).touch()

    log = tmp_path / 'calls'
    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + '''
import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as output:
    print(json.dumps(sys.argv[1:]), file=output)
if os.getenv('FAIL_SERVICE') in sys.argv:
    sys.exit(7)
''')
    docker.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('CALL_LOG', str(log))

    def run(*args, fail_service=''):
        result = subprocess.run(
            [root / 'argus', *args], cwd=tmp_path, env={**os.environ, 'FAIL_SERVICE': fail_service},
            capture_output=True, text=True, check=False,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    return request.param, root, run
