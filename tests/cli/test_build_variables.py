"""Generate shared variable definitions in an isolated source tree."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = 'packages/common/variables.json'
OUTPUTS = (
    'apps/api/variables.go',
    'apps/prophet/api-go/internal/publicforecast/variables.go',
    'apps/prophet/src/prophet/variables.py',
    'apps/web/src/lib/variables.ts',
)


def build(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([root / 'tools/schema/build-variables', *args],
                          capture_output=True, text=True, check=False)


def test_committed_definitions_are_current():
    result = build(ROOT, '--check')
    assert result.returncode == 0, result.stderr


def test_changed_unit_is_reported_then_generated_for_every_service(tmp_path):
    for name in (SOURCE, 'tools/schema/build-variables', *OUTPUTS):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, tmp_path / name)
    source = tmp_path / SOURCE
    variables = json.loads(source.read_text(encoding='utf-8'))
    variables['v']['unit'] = 'm/s'
    source.write_text(json.dumps(variables), encoding='utf-8')
    before = (tmp_path / OUTPUTS[0]).read_text(encoding='utf-8')

    stale = build(tmp_path, '--check')
    assert stale.returncode == 1
    assert all(name in stale.stderr for name in OUTPUTS)
    assert (tmp_path / OUTPUTS[0]).read_text(encoding='utf-8') == before

    result = build(tmp_path)
    assert result.returncode == 0, result.stderr
    assert all('"m/s"' in (tmp_path / name).read_text(encoding='utf-8') for name in OUTPUTS)
    assert build(tmp_path, '--check').returncode == 0
