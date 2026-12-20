"""Select Ruff and Go checks for source files in the current Git change."""

import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

Check = tuple[str, str, list[tuple[str, ...]]]


def _is_python(path: Path) -> bool:
    if path.suffix:
        return path.suffix in {".py", ".pyi"}
    # Some project scripts have a Python shebang and no filename extension.
    with path.open("rb") as source:
        return bool(re.match(rb"^#![^\n]*[ /]python(?:\d+(?:\.\d+)*)?(?:\s|$)", source.readline(256)))


def lint_checks(paths: set[str], root: Path) -> list[Check]:
    """Consume changed Python and Go files and return read-only lint commands."""
    python_files = []
    go_packages: dict[str, list[str]] = defaultdict(list)
    for path in sorted(paths):
        source = root / path
        if source.is_symlink() or not source.is_file():
            continue
        if source.suffix == ".go":
            go_packages[str(Path(path).parent)].append(path)
        elif _is_python(source):
            python_files.append(path)

    checks: list[Check] = []
    if python_files:
        command = ("uv", "tool", "run", "--from", "ruff==0.16.9", "ruff", "check", "--no-fix", "--", *python_files)
        checks.append(("Python lint (Ruff)", ", ".join(python_files), [command]))
        paths.difference_update(python_files)
    for directory, files in go_packages.items():
        # Vet needs the rest of the package to resolve types and imports.
        commands = [
            ("python3", "tools/dev/lint_checks.py", *files),
            ("go", "-C", directory, "vet", "."),
        ]
        checks.append(("Go lint (gofmt and go vet)", ", ".join(files), commands))
        paths.difference_update(files)
    return checks


if __name__ == "__main__":
    # gofmt -l lists unformatted files but returns zero when parsing succeeds.
    result = subprocess.run(["gofmt", "-l", "--", *sys.argv[1:]], stdout=subprocess.PIPE, check=False)
    sys.stdout.buffer.write(result.stdout)
    sys.exit(result.returncode or int(bool(result.stdout)))
