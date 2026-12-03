"""Tests for the built-in ReAct tool suite and plan/build permission gate."""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nexus.drops import SEND_FILE_TOOL_SCHEMA
from nexus.tools import (
    AGENT_MODES,
    BLOCKED_READ_NAMES,
    IGNORED_DIRS,
    READ_ONLY_TOOLS,
    WRITE_TOOLS,
    _is_plan_command_blocked,
    _resolve_workspace_path,
    _scrubbed_env,
    execute_tool_call,
    get_tool_schemas,
    normalize_agent_mode,
    tool_edit_file,
    tool_glob_files,
    tool_grep_search,
    tool_list_dir,
    tool_load_skill,
    tool_read_file,
    tool_run_command,
    tool_send_file,
    tool_write_file,
)

BUILD_TOOL_NAMES = {
    "read_file",
    "list_dir",
    "glob_files",
    "grep_search",
    "write_file",
    "edit_file",
    "run_command",
    "load_skill",
    "send_file",
}


@pytest.fixture()
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


# ---------------------------------------------------------------------------
# Constants, modes and schemas
# ---------------------------------------------------------------------------


def test_constants_are_partitioned() -> None:
    assert AGENT_MODES == ("build", "plan")
    assert READ_ONLY_TOOLS.isdisjoint(WRITE_TOOLS)
    assert {"read_file", "load_skill"} <= READ_ONLY_TOOLS
    assert {"write_file", "edit_file", "send_file"} == WRITE_TOOLS
    assert ".git" in IGNORED_DIRS and "__pycache__" in IGNORED_DIRS
    assert ".env" in BLOCKED_READ_NAMES


def test_normalize_agent_mode() -> None:
    assert normalize_agent_mode(None) == "build"
    assert normalize_agent_mode("") == "build"
    assert normalize_agent_mode("  BUILD ") == "build"
    assert normalize_agent_mode("plan") == "plan"
    with pytest.raises(ValueError):
        normalize_agent_mode("yolo")


def test_build_schemas_include_all_nine_tools() -> None:
    schemas = get_tool_schemas(agent_mode="build")
    names = [item["function"]["name"] for item in schemas]
    assert len(names) == 9
    assert set(names) == BUILD_TOOL_NAMES
    for item in schemas:
        assert item["type"] == "function"
        assert item["function"]["parameters"]["type"] == "object"

    send_schema = next(
        item for item in schemas if item["function"]["name"] == "send_file"
    )
    assert send_schema == SEND_FILE_TOOL_SCHEMA


def test_plan_schemas_omit_write_tools() -> None:
    schemas = get_tool_schemas(agent_mode="plan")
    names = {item["function"]["name"] for item in schemas}
    assert names == {
        "read_file",
        "list_dir",
        "glob_files",
        "grep_search",
        "run_command",
        "load_skill",
    }
    assert names.isdisjoint(WRITE_TOOLS)

    run_schema = next(
        item for item in schemas if item["function"]["name"] == "run_command"
    )
    assert "read-only" in run_schema["function"]["description"].lower()

    no_skills = get_tool_schemas(agent_mode="plan", include_skills=False)
    assert "load_skill" not in {item["function"]["name"] for item in no_skills}


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


def test_read_file_window_and_line_numbers(ws: Path) -> None:
    target = ws / "demo.txt"
    target.write_text("\n".join(f"line {i}" for i in range(1, 301)), encoding="utf-8")

    result = tool_read_file(ws, path="demo.txt")
    assert result["ok"] is True
    assert result["path"] == "demo.txt"
    assert result["start_line"] == 1
    assert result["end_line"] == 160
    assert result["total_lines"] == 300
    assert result["truncated"] is True
    assert result["content"].splitlines()[0] == "1: line 1"
    assert result["content"].splitlines()[-1] == "160: line 160"

    window = tool_read_file(ws, path="demo.txt", start_line=250, end_line=260)
    assert window["ok"] is True
    assert window["start_line"] == 250
    assert window["end_line"] == 260
    assert window["content"].splitlines()[0] == "250: line 250"
    assert len(window["content"].splitlines()) == 11


def test_read_file_caps_window_at_200_lines(ws: Path) -> None:
    (ws / "big.txt").write_text("\n".join(f"row {i}" for i in range(1, 501)), encoding="utf-8")
    result = tool_read_file(ws, path="big.txt", start_line=1, end_line=900)
    assert result["ok"] is True
    assert result["end_line"] == 200
    assert len(result["content"].splitlines()) == 200


def test_read_file_rejects_binary(ws: Path) -> None:
    (ws / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    result = tool_read_file(ws, path="blob.bin")
    assert result["ok"] is False
    assert "binary" in result["error"]


def test_read_file_rejects_secrets_lockfiles_and_traversal(
    ws: Path, tmp_path: Path
) -> None:
    (ws / ".env").write_text("API_KEY=hunter2\n", encoding="utf-8")
    (ws / "package-lock.json").write_text("{}", encoding="utf-8")
    (ws / "id_rsa").write_text("PRIVATE", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("secret outside", encoding="utf-8")
    os.symlink(tmp_path / "outside.txt", ws / "escape.txt")

    assert tool_read_file(ws, path=".env")["ok"] is False
    assert tool_read_file(ws, path="package-lock.json")["ok"] is False
    assert tool_read_file(ws, path="id_rsa")["ok"] is False

    traversal = tool_read_file(ws, path="../outside.txt")
    assert traversal["ok"] is False
    assert "escapes workspace" in traversal["error"]

    symlinked = tool_read_file(ws, path="escape.txt")
    assert symlinked["ok"] is False
    assert "escapes workspace" in symlinked["error"]


# ---------------------------------------------------------------------------
# list_dir / glob_files / grep_search
# ---------------------------------------------------------------------------


def test_list_dir_dirs_first_and_ignored_skipped(ws: Path) -> None:
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / "__pycache__").mkdir()
    (ws / "b.txt").write_text("b", encoding="utf-8")
    (ws / "a.txt").write_text("a", encoding="utf-8")

    result = tool_list_dir(ws)
    assert result["ok"] is True
    assert result["entries"] == ["src/", "a.txt", "b.txt"]
    assert result["truncated"] is False

    capped = tool_list_dir(ws, max_entries=2)
    assert len(capped["entries"]) == 2
    assert capped["truncated"] is True


def test_glob_files_skips_ignored_dirs(ws: Path) -> None:
    (ws / "src" / "nested").mkdir(parents=True)
    (ws / "src" / "a.py").write_text("a", encoding="utf-8")
    (ws / "src" / "nested" / "b.py").write_text("b", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "c.py").write_text("c", encoding="utf-8")
    (ws / "readme.md").write_text("md", encoding="utf-8")
    (ws.parent / "outside.py").write_text("outside", encoding="utf-8")

    result = tool_glob_files(ws, pattern="*.py")
    assert result["ok"] is True
    assert result["files"] == ["src/a.py", "src/nested/b.py"]

    trimmed = tool_glob_files(ws, pattern="*.py", max_results=1)
    assert trimmed["files"] == ["src/a.py"]
    assert trimmed["truncated"] is True

    assert tool_glob_files(ws, pattern="**/*.md")["files"] == ["readme.md"]

    escape = tool_glob_files(ws, pattern="../*.py")
    assert escape["ok"] is False
    assert "inside the workspace" in escape["error"]


def test_grep_search_skips_ignored_dirs(ws: Path) -> None:
    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("NEEDLE one\nother\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("NEEDLE git\n", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "mod.txt").write_text("NEEDLE cache\n", encoding="utf-8")

    result = tool_grep_search(ws, pattern="NEEDLE")
    assert result["ok"] is True
    assert len(result["matches"]) == 1
    assert "src/app.py" in result["matches"][0]
    assert all(".git" not in row for row in result["matches"])
    assert all("__pycache__" not in row for row in result["matches"])

    direct = tool_grep_search(ws, pattern="one", path="src/app.py")
    assert direct["ok"] is True
    assert direct["matches"]

    bad = tool_grep_search(ws, pattern="[unclosed")
    assert bad["ok"] is False


# ---------------------------------------------------------------------------
# write_file / edit_file guards
# ---------------------------------------------------------------------------


def test_write_file_atomic_success(ws: Path) -> None:
    result = tool_write_file(ws, path="src/nested/note.txt", content="hello")
    assert result["ok"] is True
    assert result["bytes"] == 5
    assert (ws / "src" / "nested" / "note.txt").read_text(encoding="utf-8") == "hello"
    assert list((ws / "src" / "nested").glob("*.tmp")) == []


def test_write_file_refuses_secrets_locked_and_escape(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert tool_write_file(ws, path=".env", content="X=1")["ok"] is False
    assert tool_write_file(ws, path=".git/config", content="x")["ok"] is False
    assert (
        tool_write_file(
            ws, path="config/harness/hooks.json", content='{"hooks": []}'
        )["ok"]
        is False
    )
    assert tool_write_file(ws, path="config/sim_policy.json", content="{}")["ok"] is False
    assert (
        tool_write_file(ws, path="config/policies/self_rewrite.json", content="{}")["ok"]
        is False
    )

    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, ws / "link")
    escaped = tool_write_file(ws, path="link/pwn.txt", content="no")
    assert escaped["ok"] is False
    assert "escapes workspace" in escaped["error"]
    assert not (outside / "pwn.txt").exists()

    monkeypatch.setenv("NEXUS_PROTECTED_PATHS", str(ws))
    protected = tool_write_file(ws, path="note.txt", content="no")
    assert protected["ok"] is False
    assert "NEXUS_PROTECTED_PATHS" in protected["error"]
    assert not (ws / "note.txt").exists()


def test_write_file_size_limit(ws: Path) -> None:
    result = tool_write_file(ws, path="big.txt", content="x" * (524288 + 1))
    assert result["ok"] is False
    assert "limit" in result["error"]


def test_edit_file_replaces_all_occurrences(ws: Path) -> None:
    target = ws / "code.py"
    target.write_text("foo = 1\nfoo = 2\nbar = 3\n", encoding="utf-8")

    result = tool_edit_file(ws, path="code.py", search="foo", replace="baz")
    assert result["ok"] is True
    assert result["replacements"] == 2
    assert target.read_text(encoding="utf-8") == "baz = 1\nbaz = 2\nbar = 3\n"

    missing = tool_edit_file(ws, path="code.py", search="nope", replace="x")
    assert missing["ok"] is False
    assert "not found" in missing["error"]

    empty = tool_edit_file(ws, path="code.py", search="", replace="x")
    assert empty["ok"] is False
    assert "required" in empty["error"]


# ---------------------------------------------------------------------------
# run_command
# ---------------------------------------------------------------------------


def test_run_command_normal_execution(ws: Path) -> None:
    result = tool_run_command(ws, command="echo hello")
    assert result["ok"] is True
    assert result["exit_code"] == 0
    assert result["timed_out"] is False
    assert result["stdout"].strip() == "hello"

    failed = tool_run_command(ws, command="exit 3")
    assert failed["ok"] is False
    assert failed["exit_code"] == 3


def test_run_command_timeout_kills_process_group(ws: Path) -> None:
    started = time.monotonic()
    result = tool_run_command(ws, command="sleep 30", timeout_s=1)
    elapsed = time.monotonic() - started
    assert result["ok"] is False
    assert result["timed_out"] is True
    assert elapsed < 10


def test_run_command_scrubs_secret_environment(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEXUS_TEST_API_KEY", "super-secret")
    monkeypatch.setenv("NEXUS_TEST_PASSWORD", "hunter2")
    command = (
        "python3 -c \"import os; "
        "print(os.environ.get('NEXUS_TEST_API_KEY', 'missing')); "
        "print(os.environ.get('NEXUS_TEST_PASSWORD', 'missing'))\""
    )
    result = tool_run_command(ws, command=command)
    assert result["ok"] is True
    assert result["stdout"].split() == ["missing", "missing"]

    env = _scrubbed_env()
    assert "NEXUS_TEST_API_KEY" not in env
    assert "NEXUS_TEST_PASSWORD" not in env
    assert "PATH" in env


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf things",
        "mv a b",
        "cp a b",
        "chmod +x run.sh",
        "dd if=/dev/zero of=disk.img",
        "git commit -m 'x'",
        "git push origin main",
        "git reset --hard",
        "sed -i 's/a/b/' file.txt",
        "pip install requests",
        "npm install",
        "echo hi > out.txt",
        "echo hi >> out.txt",
        "python3 -c \"open('x.txt', 'w').write('hi')\"",
        "sudo apt update",
        "ls | tee out.txt",
    ],
)
def test_plan_mode_blocks_mutating_commands(command: str) -> None:
    assert _is_plan_command_blocked(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "ls",
        "echo hello",
        "echo hello > /dev/null",
        "echo hello 2>/dev/null",
        "echo hello 2>&1",
        "git status",
        "rg NEEDLE src",
    ],
)
def test_plan_mode_allows_read_only_commands(command: str) -> None:
    assert _is_plan_command_blocked(command) is None


def test_run_command_enforces_plan_mode(ws: Path) -> None:
    blocked = tool_run_command(ws, command="rm -rf src", agent_mode="plan")
    assert blocked["ok"] is False
    assert "plan mode" in blocked["error"]

    allowed = tool_run_command(ws, command="echo hello", agent_mode="plan")
    assert allowed["ok"] is True
    assert allowed["stdout"].strip() == "hello"


# ---------------------------------------------------------------------------
# load_skill / send_file
# ---------------------------------------------------------------------------


class _FakeTree:
    def __init__(self, bodies: dict[str, str]) -> None:
        self._bodies = bodies
        self.skill_names = tuple(sorted(bodies))

    def load_skill_body(self, name: str) -> str:
        return self._bodies.get(name, "")


def test_load_skill_from_tree() -> None:
    tree = _FakeTree({"alpha": "# Alpha\nbody"})
    result = tool_load_skill(tree, name="alpha")
    assert result == {"ok": True, "name": "alpha", "content": "# Alpha\nbody"}

    missing = tool_load_skill(tree, name="beta")
    assert missing["ok"] is False
    assert "alpha" in missing["error"]

    assert tool_load_skill(tree, name="")["ok"] is False


def test_send_file_delivers_to_drop_dir(tmp_path: Path) -> None:
    drop_dir = tmp_path / "drops"
    result = tool_send_file(
        filename="notes/summary.md", content="# hi\n", drop_dir=drop_dir
    )
    assert result["ok"] is True
    assert Path(result["path"]).read_text(encoding="utf-8") == "# hi\n"
    assert result["bytes"] == 5

    unsafe = tool_send_file(filename="../escape.txt", content="x", drop_dir=drop_dir)
    assert unsafe["ok"] is False


# ---------------------------------------------------------------------------
# execute_tool_call dispatcher
# ---------------------------------------------------------------------------


def test_execute_tool_call_dict_and_json_arguments(ws: Path) -> None:
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")

    result, summary = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "a.txt"}}, workspace=ws
    )
    assert result["ok"] is True
    assert "read_file" in summary

    result, _ = execute_tool_call(
        {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})},
        workspace=ws,
    )
    assert result["ok"] is True


def test_execute_tool_call_malformed_json(ws: Path) -> None:
    result, summary = execute_tool_call(
        {"name": "read_file", "arguments": "{not json"}, workspace=ws
    )
    assert result["ok"] is False
    assert "invalid JSON" in result["error"]
    assert "invalid arguments" in summary


def test_execute_tool_call_unknown_and_missing_name(ws: Path) -> None:
    result, _ = execute_tool_call({"name": "nope", "arguments": {}}, workspace=ws)
    assert result["ok"] is False
    assert "unknown tool" in result["error"]

    result, _ = execute_tool_call({"arguments": {}}, workspace=ws)
    assert result["ok"] is False
    assert "required" in result["error"]


def test_execute_tool_call_plan_mode_refuses_writes(ws: Path) -> None:
    result, summary = execute_tool_call(
        {"name": "write_file", "arguments": {"path": "x.txt", "content": "no"}},
        workspace=ws,
        agent_mode="plan",
    )
    assert result["ok"] is False
    assert "plan mode" in result["error"]
    assert "plan mode" in summary
    assert not (ws / "x.txt").exists()

    result, _ = execute_tool_call(
        {
            "name": "edit_file",
            "arguments": {"path": "x.txt", "search": "a", "replace": "b"},
        },
        workspace=ws,
        agent_mode="plan",
    )
    assert result["ok"] is False

    result, _ = execute_tool_call(
        {
            "name": "send_file",
            "arguments": {"filename": "x.txt", "content": "no"},
        },
        workspace=ws,
        agent_mode="plan",
    )
    assert result["ok"] is False


def test_execute_tool_call_send_file_and_run_command(ws: Path, tmp_path: Path) -> None:
    drop_dir = tmp_path / "drops"
    result, summary = execute_tool_call(
        {
            "name": "send_file",
            "arguments": {"filename": "out.txt", "content": "payload"},
        },
        workspace=ws,
        drop_dir=drop_dir,
    )
    assert result["ok"] is True
    assert (drop_dir / "out.txt").read_text(encoding="utf-8") == "payload"
    assert "send_file" in summary

    result, _ = execute_tool_call(
        {"name": "run_command", "arguments": {"command": "echo hi"}},
        workspace=ws,
    )
    assert result["ok"] is True

    result, _ = execute_tool_call(
        {"name": "run_command", "arguments": {"command": "rm -rf x"}},
        workspace=ws,
        agent_mode="plan",
    )
    assert result["ok"] is False


def test_execute_tool_call_pretooluse_hook_blocks(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")
    events: list[tuple[str, dict]] = []

    fake_harness = types.ModuleType("nexus.harness")

    def run_hooks(tree, event, payload, *, workspace):
        events.append((event, payload))
        return SimpleNamespace(allowed=False, reason="read-only demo")

    fake_harness.run_hooks = run_hooks  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nexus.harness", fake_harness)

    tree = SimpleNamespace(hooks=[{"event": "PreToolUse"}])
    result, summary = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "a.txt"}},
        workspace=ws,
        harness_tree=tree,
    )
    assert result["ok"] is False
    assert result["error"].startswith("Blocked by PreToolUse hook:")
    assert "read-only demo" in summary
    assert [event for event, _ in events] == ["PreToolUse"]


def test_execute_tool_call_runs_posttooluse_hook(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")
    events: list[str] = []

    fake_harness = types.ModuleType("nexus.harness")

    def run_hooks(tree, event, payload, *, workspace):
        events.append(event)
        return SimpleNamespace(allowed=True, reason="")

    fake_harness.run_hooks = run_hooks  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nexus.harness", fake_harness)

    tree = SimpleNamespace(hooks=[{"event": "PreToolUse"}])
    result, _ = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "a.txt"}},
        workspace=ws,
        harness_tree=tree,
    )
    assert result["ok"] is True
    assert events == ["PreToolUse", "PostToolUse"]


def test_execute_tool_call_plan_write_blocks_before_hooks(
    ws: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    fake_harness = types.ModuleType("nexus.harness")

    def run_hooks(tree, event, payload, *, workspace):
        calls.append(event)
        return SimpleNamespace(allowed=True, reason="")

    fake_harness.run_hooks = run_hooks  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nexus.harness", fake_harness)

    tree = SimpleNamespace(hooks=[{}])
    result, _ = execute_tool_call(
        {"name": "write_file", "arguments": {"path": "x.txt", "content": "no"}},
        workspace=ws,
        agent_mode="plan",
        harness_tree=tree,
    )
    assert result["ok"] is False
    assert calls == []
    assert not (ws / "x.txt").exists()


def test_resolve_workspace_path_guards(ws: Path) -> None:
    assert _resolve_workspace_path(ws, "") == (None, "path is required")
    assert _resolve_workspace_path(ws, "bad\x00name")[0] is None
    assert _resolve_workspace_path(ws, "../x")[0] is None
    resolved, error = _resolve_workspace_path(ws, "new/file.txt", allow_missing=True)
    assert error is None
    assert resolved == (ws / "new" / "file.txt").resolve()


# ---------------------------------------------------------------------------
# Rich tool-call summaries
# ---------------------------------------------------------------------------


def test_execute_tool_call_summaries_are_high_signal(ws: Path) -> None:
    (ws / "big.txt").write_text("\n".join(f"row {i}" for i in range(1, 121)), encoding="utf-8")

    _, read_summary = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "big.txt"}}, workspace=ws
    )
    assert read_summary == "read_file  big.txt (L1-120)"

    _, write_summary = execute_tool_call(
        {"name": "write_file", "arguments": {"path": "note.txt", "content": "a\nb\nc"}},
        workspace=ws,
    )
    assert write_summary == "write_file  note.txt (3 lines, 5 B)"

    (ws / "code.py").write_text("foo\nfoo\n", encoding="utf-8")
    _, edit_summary = execute_tool_call(
        {
            "name": "edit_file",
            "arguments": {"path": "code.py", "search": "foo", "replace": "bar"},
        },
        workspace=ws,
    )
    assert edit_summary == "edit_file  code.py (+1/-1, 2x)"

    _, run_summary = execute_tool_call(
        {"name": "run_command", "arguments": {"command": "echo hi"}}, workspace=ws
    )
    assert run_summary == "run_command  $ echo hi -> exit 0"

    (ws / "src").mkdir()
    (ws / "src" / "app.py").write_text("NEEDLE one\n", encoding="utf-8")
    _, grep_summary = execute_tool_call(
        {"name": "grep_search", "arguments": {"pattern": "NEEDLE", "path": "src"}},
        workspace=ws,
    )
    assert grep_summary == "grep_search  /NEEDLE/ -> 1 matches"

    _, glob_summary = execute_tool_call(
        {"name": "glob_files", "arguments": {"pattern": "*.py"}}, workspace=ws
    )
    assert glob_summary == "glob_files  *.py -> 2 files"


def test_format_opencode_tool_step_read_edit_bash(tmp_path: Path) -> None:
    from nexus.backends import _format_opencode_tool_step

    read_part = {
        "tool": "read",
        "callID": "c_read",
        "state": {
            "status": "running",
            "input": {"filePath": "src/app.py", "offset": 10, "limit": 20},
        },
    }
    tname, summary, call_id, status = _format_opencode_tool_step(read_part, tmp_path)
    assert (tname, call_id, status) == ("read", "c_read", "running")
    assert summary == "read  src/app.py  (L10-30)"

    edit_part = {
        "tool": "edit",
        "state": {
            "status": "completed",
            "input": {"filePath": "app.py", "oldString": "a\nb", "newString": "a\nb\nc"},
        },
    }
    _, edit_summary, _, _ = _format_opencode_tool_step(edit_part, tmp_path)
    assert edit_summary == "edit  app.py (+3/-2 lines)"

    bash_part = {
        "tool": "bash",
        "state": {
            "status": "completed",
            "input": {"command": "pytest -q"},
            "metadata": {"exit": 0},
        },
    }
    _, bash_summary, _, _ = _format_opencode_tool_step(bash_part, tmp_path)
    assert bash_summary == "bash  $ pytest -q [exit 0]"


def test_opencode_call_id_deduplicates_and_enriches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nexus.backends as backends
    from nexus.events import read_events

    monkeypatch.setattr(backends.shutil, "which", lambda name: f"/usr/bin/{name}")

    def _tool_line(*, status: str, exit_code: int | None = None) -> str:
        state: dict = {"status": status, "input": {"command": "pytest -q"}}
        if exit_code is not None:
            state["metadata"] = {"exit": exit_code}
        return json.dumps(
            {
                "type": "tool",
                "part": {"type": "tool", "tool": "bash", "callID": "call_1", "state": state},
            }
        )

    lines = [
        _tool_line(status="running"),
        _tool_line(status="running"),
        _tool_line(status="completed", exit_code=0),
    ]

    def _fake_run(argv, timeout_s, on_stdout_line=None, **_kwargs):
        for line in lines:
            if on_stdout_line is not None:
                on_stdout_line(line)
        return 0, "\n".join(lines) + "\n", "", False

    monkeypatch.setattr(backends, "_run_subprocess_bounded", _fake_run)

    streamed: list[str] = []
    bus = tmp_path / "events.jsonl"
    res = backends.execute_route(
        "tr_dedup01",
        "code",
        {"backend": "opencode", "model": "opencode/mock-free", "quota_tier": "FREE", "timeout_s": 5},
        "hi",
        events_path=bus,
        inject_square=False,
        emit_stderr=False,
        on_stream=lambda kind, payload: streamed.append(payload) if kind == "tool" else None,
    )

    assert res.status == "DONE"
    assert streamed == ["bash  $ pytest -q", "bash  $ pytest -q [exit 0]"]
    emitted = read_events(path=bus, trace_id="tr_dedup01")
    running_tool_steps = [
        e
        for e in emitted
        if e.get("status") == "RUNNING" and str(e.get("step", "")).startswith("tool:")
    ]
    assert len(running_tool_steps) == 1
