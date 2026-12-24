import os
import subprocess
import sys
from pathlib import Path

CLIO_ROOT = Path(__file__).resolve().parents[1]


def test_normalization_imports_as_application_module() -> None:
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    api_python = CLIO_ROOT / ".venv" / "bin" / "python"
    python = str(api_python) if api_python.is_file() else sys.executable

    result = subprocess.run(
        [python, "-c", "import clio.normalization.normalize"],
        cwd=CLIO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_scheduling_and_file_backfill_do_not_load_numeric_stack():
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
from clio.config import load_observation_config
load_observation_config()
import clio.scheduler.jobs
import clio.normalization.normalize
import clio.backfill.main
import clio.backfill.files
heavy = {'pandas', 'numpy', 'pyarrow', 'scipy', 'astropy', 'sunpy'}
assert not heavy.intersection(sys.modules), heavy.intersection(sys.modules)
assert 'clio.backfill.numeric' not in sys.modules
"""],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
