"""Generate or check the JSON Schema contracts served by Clio's Go API."""

import argparse
import json
from pathlib import Path

from clio_contracts.wire import CONTRACTS

DIRECTORY = Path(__file__).resolve().parents[2] / 'contracts'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='fail if generated schemas differ')
    options = parser.parse_args(argv)
    stale = []
    for name, model in CONTRACTS.items():
        path = DIRECTORY / f'{name}.json'
        schema = json.dumps(model.model_json_schema(mode='serialization'), indent=2, sort_keys=True) + '\n'
        if options.check:
            if not path.is_file() or path.read_text() != schema:
                stale.append(path.name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(schema)
    if stale:
        print('Regenerate Clio JSON schemas with python -m clio.contracts: ' + ', '.join(stale))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
