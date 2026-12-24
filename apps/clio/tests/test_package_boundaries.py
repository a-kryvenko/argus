"""Collection, normalization and backfill depend on shared modules in one direction."""
import ast
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'src' / 'clio'


@pytest.mark.parametrize('package, forbidden', [
    ('files', ('ouroboros', 'normalization', 'backfill')),
    ('ouroboros', ('normalization', 'backfill')),
    ('normalization', ('ouroboros', 'backfill')),
    ('backfill', ('ouroboros',)),
])
def test_packages_do_not_import_their_consumers(package, forbidden):
    imported = set()
    for path in (SOURCE / package).rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom):
                imported.update([node.module, *(f'{node.module}.{alias.name}' for alias in node.names)])
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
    prefixes = tuple(f'clio.{name}' for name in forbidden)
    assert not [name for name in imported if name and name.startswith(prefixes)]
