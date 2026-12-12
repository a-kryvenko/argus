"""Select pytest suites and run them in the same projects as scripts/test-python."""

from collections import defaultdict
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path

Check = tuple[str, str, list[tuple[str, ...]]]
APPS = ("apps/api", "apps/clio", "apps/intelligence", "apps/prophet")
COMMON = "packages/common"
CLIO_CONTRACTS = "packages/clio-contracts"
FORECAST = "packages/forecast"
CONSUMERS = {
    COMMON: (*APPS, FORECAST, "packages/forecast-core", "packages/intelligence-core"),
    FORECAST: ("apps/prophet", "packages/forecast-core"),
}
RUNTIME = "tests/runtime"
BOUNDARIES = "tests/architecture/test_boundaries.py"
PROJECT_TESTS = {
    "dev": "tests/cli/test_dev_check.py",
    "tools/dev/*": "tests/cli/test_dev_check.py",
    ".harness/*": "tests/cli/test_agent_profiles.py",
    ".claude/agents/*.md": "tests/cli/test_agent_profiles.py",
    ".codex/agents/*.toml": "tests/cli/test_agent_profiles.py",
    "AGENTS.md": "tests/cli/test_agent_profiles.py",
    "CLAUDE.md": "tests/cli/test_agent_profiles.py",
    "argus": "tests/cli",
    "scripts/run": "tests/cli",
    "scripts/logs": "tests/cli",
    "deploy.sh": "tests/cli",
    "scripts/deployment/*": "tests/deployment",
    "docker-compose*.yml": "tests/deployment",
    ".deploy/*": "tests/deployment",
    ".docker/*": "tests/deployment",
    ".github/workflows/argus-deploy.yml": "tests/deployment",
    ".github/workflows/architecture-docs.yml": BOUNDARIES,
    "pyproject.toml": BOUNDARIES,
    "uv.lock": BOUNDARIES,
}


def _pytest_targets(path: str, root: Path) -> Iterator[tuple[str, str]]:
    for pattern, target in PROJECT_TESTS.items():
        if fnmatchcase(path, pattern):
            yield RUNTIME, target
            return

    if path.startswith(CLIO_CONTRACTS + "/") and not path.endswith((".go", "/go.mod", "/go.sum")):
        for project in (*APPS, COMMON, FORECAST):
            yield project, project + "/tests"
        yield RUNTIME, BOUNDARIES
        return

    owner = "/".join(path.split("/")[:2])
    if path.startswith("tests/"):
        project, suite = RUNTIME, "tests"
    elif owner in (*APPS, COMMON, FORECAST):
        project, suite = owner, f"{owner}/tests"
    else:
        project, suite = "", ""

    if suite and path.startswith(suite + "/"):
        file = Path(path)
        if file.match("test_*.py") and (root / file).is_file():
            yield project, path
        elif path.startswith(suite + "/integration/") and (root / suite / "integration").is_dir():
            yield project, suite + "/integration"
        elif project == RUNTIME and file.parts[1] in {"architecture", "cli", "deployment", "storage"}:
            yield project, "/".join(file.parts[:2])
        elif file.suffix != ".md":
            yield project, suite
        return

    if path == "configs/project.yaml":
        for project in (*APPS, COMMON):
            yield project, project + "/tests"
        return
    if path == "apps/prophet/api-go/publicforecast/catalog.json":
        owner = COMMON  # Also packaged by common.publicforecast via a symlink.
    elif path == "configs/models_registry.yaml" or path.startswith(("configs/models/", "configs/evaluations/")):
        for project in ("apps/api", "apps/prophet", "apps/intelligence"):
            yield project, project + "/tests"
        return
    elif not project or path.endswith((".go", "/go.mod", "/go.sum", ".md")):
        return
    elif not path.startswith(owner + "/src/"):
        relative = path.removeprefix(owner + "/")
        if relative not in {"pyproject.toml", "uv.lock", "alembic.ini", ".python-version"}:
            return
        if owner in APPS and relative in {"pyproject.toml", "uv.lock"}:
            yield RUNTIME, "tests/architecture/test_isolation.py"

    yield owner, owner + "/tests"
    yield RUNTIME, BOUNDARIES
    consumers = CONSUMERS.get(owner, ())
    for consumer in consumers:
        if consumer.endswith("-core") and not (root / consumer / "pyproject.toml").is_file():
            continue
        yield consumer, consumer + "/tests"


def _pytest_command(project: str, targets: set[str]) -> tuple[str, ...]:
    # A directory target already includes files beneath it.
    targets = {target for target in targets if not any(
        target.startswith(parent + "/") for parent in targets
    )}
    args = ["uv", "run", "--locked", "--project", project]
    if project != RUNTIME:
        args.extend(("--group", "test"))
    if project == "packages/forecast-core":
        args.extend(("--extra", "models", "--extra", "datasets"))
    args.extend(("python", "-m", "pytest", "--rootdir=.", "--confcutdir=.", "--import-mode=importlib", "-rs"))
    suite = "tests" if project == RUNTIME else project + "/tests"
    if suite in targets:
        args.append("--ignore=" + suite + "/integration")
    workers = "0" if len(targets) == 1 and next(iter(targets)).endswith(".py") else "8"
    return (*args, "-n", workers, *sorted(targets))


def python_checks(unmatched: set[str], root: Path) -> list[Check]:
    """Consume matched paths and return locked commands relative to the repository."""
    suites: dict[str, set[str]] = defaultdict(set)
    reasons: dict[str, set[str]] = defaultdict(set)
    full_suite = unmatched.intersection({"scripts/test-python", ".python-version"})
    unmatched.difference_update(full_suite)
    checks: list[Check] = []
    if full_suite:
        checks.append(("Python suites", ", ".join(sorted(full_suite)), [("./scripts/test-python",)]))
    lock_files = unmatched.intersection({"pyproject.toml", "uv.lock"})
    if lock_files:
        checks.append(("Root Python lock", ", ".join(sorted(lock_files)), [("uv", "lock", "--check", "--project", ".")]))

    for path in sorted(unmatched):
        for project, target in _pytest_targets(path, root):
            suites[project].add(target)
            reasons[project].add(path)
            unmatched.discard(path)

    for project, targets in suites.items():
        # --ignore also hides explicitly selected integration files under that
        # directory, so run those separately from the owner's normal suite.
        integration = {target for target in targets if "integration" in Path(target).parts}
        regular = targets - integration
        commands = []
        if regular and not full_suite:
            commands.append(_pytest_command(project, regular))
        if integration:
            commands.append(_pytest_command(project, integration))
        if commands:
            checks.append((project, ", ".join(sorted(reasons[project])), commands))
    return checks
