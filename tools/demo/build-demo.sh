#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"

cd "$root"
export PATH="$root/.venv/bin:$PATH"
exec "$root/.venv/bin/jupyter-execute" --timeout=-1 notebooks/jupyter/studies/demo/generate_demo.ipynb
