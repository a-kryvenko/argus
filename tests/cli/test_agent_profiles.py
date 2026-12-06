"""The editor adapters expose the same specialists as the shared ownership table."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_agent_profiles_match_ownership_table() -> None:
    ownership = ROOT / ".harness/agents.md"
    role_row = r"^\| `([\w-]+)` \|[^|]*\| \[[^\]]+\]\(([^)]+)\) \|$"
    roles = dict(re.findall(role_row, ownership.read_text(), re.MULTILINE))
    assert "reviewer" in roles
    directory = ROOT / ".codex/agents"
    codex = {path.stem: tomllib.loads(path.read_text()) for path in directory.glob("*.toml")}
    claude = {}
    for path in (ROOT / ".claude/agents").glob("*.md"):
        start, metadata, prompt = path.read_text().split("---\n", 2)
        assert not start
        claude[path.stem] = {**yaml.safe_load(metadata), "prompt": prompt}

    assert set(codex) == set(claude) == set(roles)
    for role, target in roles.items():
        assert codex[role]["name"] == claude[role]["name"] == role
        guide = ownership.parent / target
        assert guide.is_file(), f"Missing guide for {role}: {guide}"
        for prompt in (codex[role]["developer_instructions"], claude[role]["prompt"]):
            assert guide.relative_to(ROOT).as_posix() in prompt.split(), role
    assert codex["reviewer"]["sandbox_mode"] == "read-only"
    assert set(claude["reviewer"]["tools"].split(", ")) == {"Read", "Glob", "Grep"}


def test_shared_instructions_are_reachable() -> None:
    entry = ROOT / "AGENTS.md"
    assert "@AGENTS.md" in (ROOT / "CLAUDE.md").read_text().splitlines()
    for guide in (entry, *(ROOT / ".harness").glob("*.md")):
        for target in re.findall(r"\[[^\]]+\]\(([^ )#]+)(?:#[^)]*)?\)", guide.read_text()):
            if "://" not in target:
                assert (guide.parent / target).is_file(), f"{guide.name} links to {target}"
