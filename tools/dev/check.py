"""Select local development checks for files changed in the main repository."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from lint_checks import lint_checks
from python_checks import Check, python_checks

ROOT = Path(__file__).resolve().parents[2]
WEB_INPUTS = {"package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml", "turbo.json", ".npmrc"}
ESLINT_INPUTS = WEB_INPUTS | {"apps/web/eslint.config.js", "apps/web/package.json", "apps/web/tsconfig.json"}
WEB_SOURCE_SUFFIXES = {".ts", ".tsx", ".cts", ".mts", ".js", ".jsx", ".cjs", ".mjs"}
DIAGRAM_INPUTS = {
    "scripts/build-architecture", "scripts/architecture-tools.json",
    ".github/workflows/architecture-docs.yml", "package.json",
}
# The two shared Go modules have their own go.mod, so go test ./... in
# a consuming service alone would omit the shared module's tests.
GO_CONSUMERS = {
    "apps/api/api-go": (),
    "apps/clio/api-go": (),
    "apps/prophet/api-go": (),
    "packages/common/src/common/publicforecast": ("apps/prophet/api-go", "apps/api/api-go"),
    "packages/clio-contracts/src/clio_contracts/observationcatalog": ("apps/clio/api-go", "apps/api/api-go"),
}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def changed_paths(base: str | None) -> set[str]:
    diff = ("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z")
    outputs = [
        git(*diff, "--cached", "--"),
        git(*diff, "--"),
        git("ls-files", "--others", "--exclude-standard", "-z", "--"),
    ]
    if base:
        commit = git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").strip()
        ancestor = git("merge-base", "HEAD", commit.decode()).strip()
        outputs.append(git(*diff, ancestor.decode(), "HEAD", "--"))
    return {os.fsdecode(path) for output in outputs for path in output.split(b"\0") if path}


def check_plan(paths: set[str]) -> tuple[list[Check], set[str]]:
    unmatched = paths.copy()
    python_tests = python_checks(unmatched, ROOT)
    remaining = paths.copy()
    plan = lint_checks(remaining, ROOT)
    unmatched.intersection_update(remaining)

    def add(name: str, inputs: list[str], *commands: tuple[str, ...]) -> None:
        if inputs:
            plan.append((name, ", ".join(sorted(inputs)), list(commands)))
            unmatched.difference_update(inputs)

    web = [
        path for path in paths if path in WEB_INPUTS
        or (path.startswith("apps/web/") and not path.endswith(".md"))
    ]
    lint = ("pnpm", "--filter", "web", "lint")
    config = sorted(paths & ESLINT_INPUTS)
    if config:
        add("ESLint (web configuration changed)", config, lint)
    else:
        sources = sorted(path for path in web if Path(path).suffix in WEB_SOURCE_SUFFIXES
                         and (ROOT / path).is_file() and not (ROOT / path).is_symlink())
        if sources:
            relative = ("./" + path.removeprefix("apps/web/") for path in sources)
            add("ESLint", sources, (*lint, "--no-warn-ignored", "--", *relative))

    plan.extend(python_tests)
    clio_contracts = [
        path for path in paths if path == "apps/clio/src/clio/contracts.py"
        or path.startswith(("apps/clio/contracts/", "packages/clio-contracts/src/"))
    ]
    add("Clio response schemas", clio_contracts,
        ("uv", "run", "--locked", "--project", "apps/clio", "python", "-m", "clio.contracts", "--check"))
    add("Web", web, ("pnpm", "--filter", "web", "check-types"), ("pnpm", "--filter", "web", "test"))
    browser = [
        path for path in web if path == "apps/web/playwright.config.ts"
        or path.startswith(("apps/web/src/app/dashboard/", "apps/web/tests/dashboard/",
                            "apps/web/tests/fixtures/", "apps/web/tests/support/"))
    ]
    add("Dashboard browser tests", browser, ("pnpm", "--filter", "web", "test:dashboard"))

    go_inputs: dict[str, list[str]] = {module: [] for module in GO_CONSUMERS}
    for path in paths:
        if path.endswith((".md", ".py")):
            continue
        modules = [module for module in GO_CONSUMERS if path.startswith(module + "/")]
        if modules:
            owner = max(modules, key=len)
            for module in (owner, *GO_CONSUMERS[owner]):
                go_inputs[module].append(path)
    for module, inputs in go_inputs.items():
        add(module, inputs, ("go", "-C", module, "test", "./..."))

    diagrams = [path for path in paths if path in DIAGRAM_INPUTS or path.startswith("docs/architecture/")]
    add("Architecture diagrams", diagrams, ("python3", "scripts/build-architecture", "--check"))
    return plan, unmatched


def main() -> int:
    parser = argparse.ArgumentParser(prog="./dev", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="run checks affected by staged, unstaged and untracked files")
    check.add_argument("--explain", action="store_true", help="print the selected commands without running them")
    check.add_argument("--base", metavar="REF", help="also include branch changes since the common ancestor with REF")
    args = parser.parse_args()

    paths = changed_paths(args.base)
    if not paths:
        print("No changed files.")
        return 0
    plan, unmatched = check_plan(paths)
    if unmatched:
        print("No automatic check for:", *(f"  {path}" for path in sorted(unmatched)), sep="\n", flush=True)

    env = os.environ.copy()
    for key in ("PYTHONPATH", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    for name, reason, commands in plan:
        print(f"{name} — {reason}", flush=True)
        for command in commands:
            print(f"  $ {shlex.join(command)}", flush=True)
            if not args.explain:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
    if plan and not args.explain:
        print("All selected commands exited successfully.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        print(f"Failed ({error.returncode}): {shlex.join(error.cmd)}", file=sys.stderr)
        sys.exit(error.returncode if error.returncode > 0 else 128 - error.returncode)
    except FileNotFoundError as error:
        sys.exit(f"Missing executable: {error.filename}")
    except KeyboardInterrupt:
        sys.exit(130)
