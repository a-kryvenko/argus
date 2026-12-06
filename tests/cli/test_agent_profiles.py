"""The editor adapters expose the same specialists as the shared ownership table."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_agent_profiles_match_ownership_table() -> None:
    ownership = (ROOT / ".harness/agents.md").read_text()
    roles = set(re.findall(r"^\| `([\w-]+)` \|", ownership, re.MULTILINE))
    assert "reviewer" in roles
    directory = ROOT / ".codex/agents"
    codex = {path.stem: tomllib.loads(path.read_text()) for path in directory.glob("*.toml")}
    claude = {}
    for path in (ROOT / ".claude/agents").glob("*.md"):
        start, metadata, prompt = path.read_text().split("---\n", 2)
        assert not start
        claude[path.stem] = {**yaml.safe_load(metadata), "prompt": prompt}

    assert set(codex) == set(claude) == roles
    for role in roles:
        assert codex[role]["name"] == claude[role]["name"] == role
        for prompt in (codex[role]["developer_instructions"], claude[role]["prompt"]):
            assert f"`{role}`" in prompt
            for guide in (".harness/agents.md", ".harness/workflow.md", "AGENTS.md"):
                assert guide in prompt and (ROOT / guide).is_file()
    assert set(claude["reviewer"]["tools"].split(", ")) == {"Read", "Glob", "Grep"}


def test_shared_instructions_are_reachable() -> None:
    entry = ROOT / "AGENTS.md"
    assert "@AGENTS.md" in (ROOT / "CLAUDE.md").read_text().splitlines()
    for guide in (entry, *(ROOT / ".harness").glob("*.md")):
        for target in re.findall(r"\[[^\]]+\]\(([^ )#]+)(?:#[^)]*)?\)", guide.read_text()):
            if "://" not in target:
                assert (guide.parent / target).is_file(), f"{guide.name} links to {target}"
