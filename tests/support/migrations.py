import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def migration_sql(domain, revision, tmp_path, *, action='upgrade'):
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/project.yaml').write_text('project: {name: test}\n')
    (tmp_path / 'configs/models_registry.yaml').write_text('models: {}\n')
    environment = {**os.environ, 'ARGUS_WORKDIR': str(tmp_path),
                   **{domain.upper() + '_DB_' + key: value for key, value in
                      {'HOST': 'localhost', 'PORT': '5432', 'NAME': domain, 'USER': 'owner', 'PASSWORD': 'p@ss:word/%'}.items()},
                   'PYTHONPATH': ''}
    python = str(ROOT / 'apps' / domain / '.venv/bin/python')
    command = [python, '-m', 'alembic', '-c', str(ROOT / 'apps' / domain / 'alembic.ini')]
    return subprocess.run([*command, action, revision, '--sql'], env=environment,
                          capture_output=True, text=True, check=False)
