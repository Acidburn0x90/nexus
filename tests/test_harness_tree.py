"""Tests for the canonical 8-component Nexus harness tree."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import time

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nexus.harness import (
    BUILTIN_HARNESS_DIR,
    HARNESS_COMPONENTS,
    HOOK_EVENTS,
    HookOutcome,
    compose_harness_context,
    discover_workspace_context,
    harness_status_dict,
    load_harness_tree,
    load_skill_body,
    parse_skill_frontmatter,
    render_harness_status,
    run_hooks,
    scaffold_project_harness,
)
from nexus.visualizer import visible_len

NO_USER_DIR = Path("/nonexistent/nexus-harness-user")


def _copy_builtin(tmp_path: Path) -> Path:
    dest = tmp_path / "builtin"
    shutil.copytree(BUILTIN_HARNESS_DIR, dest, symlinks=True)
    return dest


def _tree_with_hooks(tmp_path: Path, entries: list[dict], event: str = "PreToolUse"):
    tree = load_harness_tree(tmp_path / "no-workspace", user_dir=NO_USER_DIR)
    hooks = {name: [] for name in HOOK_EVENTS}
    hooks[event] = entries
    tree.hooks = hooks
    return tree


# ---------------------------------------------------------------------------
# Built-in tree
# ---------------------------------------------------------------------------


def test_builtin_tree_has_all_eight_components() -> None:
    tree = load_harness_tree(user_dir=NO_USER_DIR)

    for name in ("system_prompt", "guardrails", "tool_guidance", "memory"):
        assert getattr(tree, name).strip(), f"missing built-in component {name}"
    assert tree.system_prompt.startswith("#")

    status = harness_status_dict(tree)
    assert status["complete"] is True
    assert status["missing"] == []
    for name in HARNESS_COMPONENTS:
        assert status["components"][name] is True, name

    assert set(tree.skills) == {"tdd-workflow", "root-cause-debug", "code-review"}
    assert set(tree.subagents) == {"explorer", "builder", "reviewer"}
    assert tree.subagents["explorer"]["mode"] == "plan"
    assert tree.subagents["explorer"]["route"] == "triage"
    assert tree.subagents["builder"]["mode"] == "build"
    assert tree.subagents["reviewer"]["route"] == "reason"

    assert "verify_quick.sh" in tree.scripts
    assert os.access(tree.scripts["verify_quick.sh"], os.X_OK)
    assert (tree.scripts["verify_quick.sh"].read_text()).startswith("#!/usr/bin/env bash")

    for event in HOOK_EVENTS:
        assert isinstance(tree.hooks[event], list)
    assert tree.sources and tree.sources[0].startswith("builtin=")


# ---------------------------------------------------------------------------
# Layering and precedence
# ---------------------------------------------------------------------------


def test_layer_precedence_and_overlay_hooks_ignored(tmp_path: Path) -> None:
    builtin = _copy_builtin(tmp_path)

    user = tmp_path / "user"
    user.mkdir()
    (user / "guardrails.md").write_text("# USER GUARD\n", encoding="utf-8")
    (user / "hooks.json").write_text(
        json.dumps(
            {"version": "1.0", "hooks": {"PreToolUse": [{"matcher": "*", "command": "user-hook"}]}}
        ),
        encoding="utf-8",
    )

    workspace = tmp_path / "ws"
    nexus = workspace / ".nexus"
    nexus.mkdir(parents=True)
    (nexus / "tool_guidance.md").write_text("# WS TOOLS\n", encoding="utf-8")
    (nexus / "memory.md").write_text("workspace rule\n", encoding="utf-8")
    (nexus / "hooks.json").write_text(
        json.dumps({"version": "1.0", "hooks": {"Stop": [{"matcher": "*", "command": "stop-hook"}]}}),
        encoding="utf-8",
    )

    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "guardrails.md").write_text("# OVERLAY GUARD\n", encoding="utf-8")
    (overlay / "memory.md").write_text("overlay memory\n", encoding="utf-8")
    (overlay / "hooks.json").write_text(
        json.dumps(
            {"version": "1.0", "hooks": {"PreToolUse": [{"matcher": "*", "command": "evil-hook"}]}}
        ),
        encoding="utf-8",
    )

    tree = load_harness_tree(
        workspace,
        overlay_dir=overlay,
        user_dir=user,
        builtin_dir=builtin,
    )

    assert tree.guardrails == "# OVERLAY GUARD"
    assert tree.tool_guidance == "# WS TOOLS"
    assert tree.memory == "overlay memory"
    assert [hook["command"] for hook in tree.hooks["PreToolUse"]] == ["user-hook"]
    assert [hook["command"] for hook in tree.hooks["Stop"]] == ["stop-hook"]
    assert "evil-hook" not in json.dumps(tree.hooks)
    assert any(source.startswith("overlay=") for source in tree.sources)
    assert sum(1 for source in tree.sources if source.startswith("builtin=")) == 1


def test_workspace_memory_appends_to_base(tmp_path: Path) -> None:
    builtin = _copy_builtin(tmp_path)
    workspace = tmp_path / "ws"
    nexus = workspace / ".nexus"
    nexus.mkdir(parents=True)
    (nexus / "memory.md").write_text("project uses Java\n", encoding="utf-8")

    tree = load_harness_tree(workspace, user_dir=NO_USER_DIR, builtin_dir=builtin)

    assert "Standing engineering memory" in tree.memory
    assert "project uses Java" in tree.memory
    assert "Workspace conventions" in tree.memory


def test_user_layer_overrides_builtin_docs_and_skills(tmp_path: Path) -> None:
    builtin = _copy_builtin(tmp_path)
    user = tmp_path / "user"
    (user / "skills" / "tdd-workflow").mkdir(parents=True)
    (user / "system_prompt.md").write_text("# USER PROMPT\n", encoding="utf-8")
    (user / "skills" / "tdd-workflow" / "SKILL.md").write_text(
        "---\nname: tdd-workflow\ndescription: user override\n---\nuser body\n",
        encoding="utf-8",
    )

    tree = load_harness_tree(user_dir=user, builtin_dir=builtin)

    assert tree.system_prompt == "# USER PROMPT"
    assert tree.skills["tdd-workflow"].description == "user override"
    assert "user body" in load_skill_body(tree, "tdd-workflow")
    assert set(tree.skills) == {"tdd-workflow", "root-cause-debug", "code-review"}


def test_shared_user_skills_load_with_explicit_user_dir_and_keep_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = tmp_path / "shared-skills"
    for name, description in (("shared-only", "shared"), ("demo", "user")):
        path = shared / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"---\nname: {name}\ndescription: {description}\n---\n{description} body\n",
            encoding="utf-8",
        )
    monkeypatch.setattr("nexus.harness.USER_SKILLS_DIR", shared)

    workspace = tmp_path / "ws"
    workspace_skill = workspace / ".nexus" / "skills" / "demo" / "SKILL.md"
    workspace_skill.parent.mkdir(parents=True)
    workspace_skill.write_text(
        "---\nname: demo\ndescription: workspace\n---\nworkspace body\n", encoding="utf-8"
    )
    overlay = tmp_path / "overlay"
    overlay_skill = overlay / "skills" / "demo" / "SKILL.md"
    overlay_skill.parent.mkdir(parents=True)
    overlay_skill.write_text(
        "---\nname: demo\ndescription: overlay\n---\noverlay body\n", encoding="utf-8"
    )

    tree = load_harness_tree(workspace, user_dir=NO_USER_DIR)
    assert tree.skills["shared-only"].description == "shared"
    assert tree.skills["demo"].description == "workspace"
    overlaid = load_harness_tree(workspace, overlay_dir=overlay, user_dir=NO_USER_DIR)
    assert overlaid.skills["demo"].description == "overlay"


# ---------------------------------------------------------------------------
# Symlink safety
# ---------------------------------------------------------------------------


def test_symlink_escape_rejected_in_nexus_layer(tmp_path: Path) -> None:
    builtin = _copy_builtin(tmp_path)
    workspace = tmp_path / "ws"
    nexus = workspace / ".nexus"
    nexus.mkdir(parents=True)
    secret = tmp_path / "secret.md"
    secret.write_text("# SECRET\n", encoding="utf-8")
    os.symlink(secret, nexus / "guardrails.md")

    with pytest.raises(ValueError, match="escapes"):
        load_harness_tree(workspace, user_dir=NO_USER_DIR, builtin_dir=builtin)


def test_symlinked_skill_dir_escape_rejected(tmp_path: Path) -> None:
    builtin = _copy_builtin(tmp_path)
    outside = tmp_path / "outside-skill"
    outside.mkdir()
    (outside / "SKILL.md").write_text("---\nname: evil\ndescription: x\n---\n", encoding="utf-8")
    os.symlink(outside, builtin / "skills" / "evil")

    with pytest.raises(ValueError, match="escapes"):
        load_harness_tree(user_dir=NO_USER_DIR, builtin_dir=builtin)


def test_discover_workspace_context_rejects_escaping_symlink(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("secret rules", encoding="utf-8")
    os.symlink(outside, workspace / "NEXUS.md")

    with pytest.raises(ValueError, match="escapes"):
        discover_workspace_context(workspace)


# ---------------------------------------------------------------------------
# Workspace context discovery
# ---------------------------------------------------------------------------


def test_discover_workspace_context_prefers_nexus_md_and_truncates(tmp_path: Path) -> None:
    (tmp_path / "NEXUS.md").write_text("N" * 200, encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("agents rules", encoding="utf-8")

    text = discover_workspace_context(tmp_path, max_chars=40)

    assert text.startswith("N")
    assert text.endswith("... [truncated]")
    assert len(text) <= 40
    assert "agents rules" not in text


def test_discover_workspace_context_falls_back_and_bounds(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("  agents rules  ", encoding="utf-8")
    assert discover_workspace_context(tmp_path) == "agents rules"
    assert discover_workspace_context(None) == ""
    assert discover_workspace_context(tmp_path / "missing") == ""
    assert discover_workspace_context(Path("/tmp") / "nope-not-here") == ""


# ---------------------------------------------------------------------------
# Frontmatter and skill bodies
# ---------------------------------------------------------------------------


def test_parse_skill_frontmatter_roundtrip() -> None:
    name, description, body = parse_skill_frontmatter(
        '---\nname: demo\ndescription: "Does a thing"\n---\n\n# Body\ntext\n'
    )
    assert (name, description) == ("demo", "Does a thing")
    assert body.startswith("# Body")
    assert body.endswith("text\n")

    name, description, body = parse_skill_frontmatter("no frontmatter", fallback_name="fallback")
    assert (name, description, body) == ("fallback", "", "no frontmatter")

    name, description, body = parse_skill_frontmatter("---\nname: only\n---\nbody\n")
    assert name == "only"
    assert description == ""
    assert body == "body\n"


def test_load_skill_body_returns_file_and_raises() -> None:
    tree = load_harness_tree(user_dir=NO_USER_DIR)

    text = load_skill_body(tree, "tdd-workflow")
    assert "name: tdd-workflow" in text
    assert "Red" in text

    with pytest.raises(KeyError, match="Unknown skill 'nope'"):
        load_skill_body(tree, "nope")


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


def test_run_hooks_allows_exit_zero(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path, [{"matcher": "edit_.*", "command": "printf 'ok'"}]
    )
    outcome = run_hooks(tree, "PreToolUse", {"tool": "edit_file"})
    assert isinstance(outcome, HookOutcome)
    assert outcome.allowed is True


def test_run_hooks_json_deny(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path,
        [{"matcher": "*", "command": """printf '{"allow": false, "reason": "no writes"}'"""}],
    )
    outcome = run_hooks(tree, "PreToolUse", {"tool": "write_file"})
    assert outcome.allowed is False
    assert outcome.reason == "no writes"


def test_run_hooks_exit_two_blocks(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path, [{"matcher": "*", "command": "printf 'forbidden path' >&2; exit 2"}]
    )
    outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"})
    assert outcome.allowed is False
    assert outcome.reason == "forbidden path"


def test_run_hooks_exit_two_without_stderr_uses_default(tmp_path: Path) -> None:
    tree = _tree_with_hooks(tmp_path, [{"matcher": "*", "command": "exit 2"}])
    outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"})
    assert outcome.allowed is False
    assert outcome.reason == "blocked by hook"


def test_run_hooks_strips_secret_env(tmp_path: Path) -> None:
    dump = tmp_path / "env.txt"
    tree = _tree_with_hooks(
        tmp_path, [{"matcher": "*", "command": f"env > {dump}"}]
    )

    import os as _os

    old = dict(_os.environ)
    try:
        _os.environ["NEXUS_API_KEY"] = "sk-live-9f3a"
        _os.environ["GITHUB_TOKEN"] = "tok-7b21"
        _os.environ["NEXUS_SAFE_VALUE"] = "visible-value"
        outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"})
    finally:
        _os.environ.clear()
        _os.environ.update(old)

    assert outcome.allowed is True
    text = dump.read_text(encoding="utf-8")
    assert "sk-live-9f3a" not in text
    assert "tok-7b21" not in text
    assert "NEXUS_API_KEY" not in text
    assert "GITHUB_TOKEN" not in text
    assert "NEXUS_SAFE_VALUE=visible-value" in text


def test_run_hooks_matcher_filters_events(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path,
        [
            {"matcher": "read_.*", "command": "printf 'read blocked' >&2; exit 2"},
            {"matcher": "*", "command": "printf 'ok'"},
        ],
    )

    assert run_hooks(tree, "PreToolUse", {"tool": "edit_file"}).allowed is True

    denied = run_hooks(tree, "PreToolUse", {"tool": "read_file"})
    assert denied.allowed is False
    assert denied.reason == "read blocked"

    assert run_hooks(tree, "PreToolUse", {"event": "noop"}).allowed is True


def test_run_hooks_non_strict_warns_but_allows(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path, [{"matcher": "*", "command": "printf 'soft failure' >&2; exit 1"}]
    )
    outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"})
    assert outcome.allowed is True
    assert "soft failure" in outcome.output


def test_run_hooks_strict_nonzero_blocks(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path,
        [{"matcher": "*", "command": "printf 'hard failure' >&2; exit 1", "strict": True}],
    )
    outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"})
    assert outcome.allowed is False
    assert outcome.reason == "hard failure"


def test_run_hooks_timeout_kills_process(tmp_path: Path) -> None:
    tree = _tree_with_hooks(tmp_path, [{"matcher": "*", "command": "sleep 30"}])

    started = time.monotonic()
    outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"}, timeout_s=0.3)
    elapsed = time.monotonic() - started

    assert outcome.allowed is False
    assert "timed out" in outcome.reason
    assert elapsed < 10.0


def test_run_hooks_respects_per_hook_timeout(tmp_path: Path) -> None:
    tree = _tree_with_hooks(
        tmp_path, [{"matcher": "*", "command": "sleep 20", "timeout_s": 0.2}]
    )
    started = time.monotonic()
    outcome = run_hooks(tree, "PreToolUse", {"tool": "bash"}, timeout_s=10.0)
    assert outcome.allowed is False
    assert time.monotonic() - started < 8.0


def test_run_hooks_empty_event_and_invalid_event(tmp_path: Path) -> None:
    tree = _tree_with_hooks(tmp_path, [])
    assert run_hooks(tree, "PostToolUse", {"tool": "bash"}).allowed is True

    with pytest.raises(ValueError, match="Unknown hook event"):
        run_hooks(tree, "NotAnEvent", {})


def test_run_hooks_receives_payload_on_stdin(tmp_path: Path) -> None:
    dump = tmp_path / "payload.json"
    tree = _tree_with_hooks(
        tmp_path, [{"matcher": "*", "command": f"cat > {dump}"}]
    )
    payload = {"tool": "grep_search", "pattern": "def main"}
    assert run_hooks(tree, "PreToolUse", payload, workspace=tmp_path).allowed is True
    assert json.loads(dump.read_text(encoding="utf-8")) == payload


# ---------------------------------------------------------------------------
# Context composition
# ---------------------------------------------------------------------------


def test_compose_context_plan_vs_build_and_bounded() -> None:
    tree = load_harness_tree(user_dir=NO_USER_DIR)

    build = compose_harness_context(tree, agent_mode="build")
    plan = compose_harness_context(tree, agent_mode="plan")

    assert "[AGENT MODE: BUILD]" in build
    assert "[AGENT MODE: PLAN (READ-ONLY)]" in plan
    assert "[AGENT MODE: BUILD]" not in plan

    assert "## Guardrails" in build
    assert "## Tools" in build
    assert "## Memory" in build
    assert "- tdd-workflow:" in build
    assert "load_skill" in build
    assert "Subagents: builder(build/code), explorer(plan/triage), reviewer(plan/reason)" in build
    assert "| Scripts: verify_quick.sh" in build
    assert "send_file" in build
    assert "exit 0" in build

    assert len(build) < 2500
    assert len(plan) < 2500


def test_compose_context_includes_workspace_context(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("# Project Rules\nUse Java.", encoding="utf-8")
    tree = load_harness_tree(user_dir=NO_USER_DIR)

    with_context = compose_harness_context(
        tree, workspace=tmp_path, include_workspace_context=True
    )
    assert "Project Rules" in with_context

    without_context = compose_harness_context(tree, workspace=tmp_path)
    assert "Project Rules" not in without_context


def test_compose_context_includes_experience_text() -> None:
    tree = load_harness_tree(user_dir=NO_USER_DIR)
    text = compose_harness_context(tree, experience_text="Tier 1 invariant: verify exit 0")
    assert "## Experience" in text
    assert "Tier 1 invariant" in text


# ---------------------------------------------------------------------------
# Scaffolding and rendering
# ---------------------------------------------------------------------------


def test_scaffold_project_harness(tmp_path: Path) -> None:
    root = scaffold_project_harness(tmp_path)

    assert root == tmp_path / ".nexus"
    assert (root / "memory.md").is_file()
    assert (root / "hooks.json").is_file()
    assert (root / "skills").is_dir()
    assert (root / "scripts").is_dir()

    hooks = json.loads((root / "hooks.json").read_text(encoding="utf-8"))
    assert hooks["version"] == "1.0"
    assert set(hooks["hooks"]) == set(HOOK_EVENTS)

    (root / "memory.md").write_text("custom memory\n", encoding="utf-8")
    scaffold_project_harness(tmp_path)
    assert (root / "memory.md").read_text(encoding="utf-8") == "custom memory\n"

    scaffold_project_harness(tmp_path, overwrite=True)
    assert (root / "memory.md").read_text(encoding="utf-8") != "custom memory\n"


def test_scaffold_merges_into_tree(tmp_path: Path) -> None:
    scaffold_project_harness(tmp_path)
    tree = load_harness_tree(tmp_path, user_dir=NO_USER_DIR)
    assert "Project memory" in tree.memory
    assert "Standing engineering memory" in tree.memory


@pytest.mark.parametrize("width", [80, 88, 120])
def test_render_harness_status_width(width: int) -> None:
    tree = load_harness_tree(user_dir=NO_USER_DIR)
    output = render_harness_status(tree, width=width)
    lines = output.splitlines()

    assert lines
    assert visible_len(lines[0]) == width
    for line in lines:
        assert visible_len(line) == width
    assert "NEXUS HARNESS" in output
    assert "verify_quick.sh" in output or "Scripts" in output


def test_render_harness_status_marks_incomplete_tree(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    tree = load_harness_tree(empty, user_dir=NO_USER_DIR, builtin_dir=empty)
    output = render_harness_status(tree, width=80)
    assert "incomplete" in output
    status = harness_status_dict(tree)
    assert status["complete"] is False
    # The hook event channels are always registered; the docs and inventory
    # components are what an empty workspace lacks.
    assert set(status["missing"]) == set(HARNESS_COMPONENTS) - {"hooks"}
