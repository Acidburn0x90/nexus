"""CLI and REPL tests for `harness`, `h2`, agent modes, evolve flags, and doctor cleanup."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nexus.backends import ExecutionResult


def _load_cli_module():
    loader = importlib.machinery.SourceFileLoader("nexus_cli_harness_mod", str(PROJECT_ROOT / "bin" / "nexus"))
    spec = importlib.util.spec_from_loader("nexus_cli_harness_mod", loader)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _envelope(out: str) -> dict:
    payload = json.loads(out)
    assert set(payload) == {"schema", "ok", "command", "data", "error"}
    assert payload["schema"] == "nexus-cli/v1"
    return payload


def test_harness_status_render_and_envelope(capsys) -> None:
    cli = _load_cli_module()

    assert cli.main(["--no-color", "harness", "status"]) == 0
    out = capsys.readouterr().out
    assert "NEXUS HARNESS" in out
    assert "Components 8/8" in out

    assert cli.main(["--no-color", "harness", "status", "--envelope"]) == 0
    payload = _envelope(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["command"] == "harness.status"
    components = payload["data"]["components"]
    assert len(components) == 8
    assert all(components.values())
    assert payload["data"]["complete"] is True


def test_harness_init_scaffolds_nexus_dir(tmp_path: Path, capsys) -> None:
    cli = _load_cli_module()
    rc = cli.main(["--no-color", "harness", "init", "--dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
    target = tmp_path / ".nexus"
    assert (target / "memory.md").is_file()
    assert (target / "hooks.json").is_file()
    assert (target / "skills").is_dir()
    assert (target / "scripts").is_dir()
    hooks = json.loads((target / "hooks.json").read_text(encoding="utf-8"))
    assert set(hooks["hooks"]) == {"PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop"}
    assert "Initialized project harness" in out


def test_harness_skills_list_named_body_and_unknown(capsys) -> None:
    cli = _load_cli_module()

    assert cli.main(["--no-color", "harness", "skills"]) == 0
    out = capsys.readouterr().out
    assert "tdd-workflow" in out
    assert "root-cause-debug" in out

    assert cli.main(["--no-color", "harness", "skills", "tdd-workflow"]) == 0
    body = capsys.readouterr().out
    assert "name: tdd-workflow" in body
    assert "# TDD workflow" in body

    rc = cli.main(["--no-color", "harness", "skills", "definitely-not-a-skill"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "Unknown skill" in err


def test_harness_hooks_lists_events(capsys) -> None:
    cli = _load_cli_module()
    assert cli.main(["--no-color", "harness", "hooks"]) == 0
    out = capsys.readouterr().out
    for event in ("PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop"):
        assert event in out


def test_h2_run_dry_run_envelope(capsys) -> None:
    cli = _load_cli_module()
    rc = cli.main(
        [
            "--no-color",
            "h2", "run", "Test task",
            "--dry-run", "--k", "2", "--mode", "parallel", "--envelope",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    payload = _envelope(out)
    assert payload["ok"] is True
    assert payload["command"] == "h2.run"
    assert payload["data"]["dry_run"] is True
    assert payload["data"]["budget_k"] == 2
    assert "harness2 parallel" in payload["data"]["final_output"]


def test_h2_experience_and_promote(tmp_path: Path, monkeypatch, capsys) -> None:
    cli = _load_cli_module()
    experience = tmp_path / "experience"
    domain_dir = experience / "general"
    domain_dir.mkdir(parents=True)
    (domain_dir / "EXPERIENCE.md").write_text(
        "## Lesson 1 [PASS]\n- **Task:** repair parser\n- **Summary:** prove the failing test first\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NEXUS_EXPERIENCE_DIR", str(experience))

    assert cli.main(["--no-color", "h2", "experience", "--envelope"]) == 0
    payload = _envelope(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["data"]["domains"][0]["domain"] == "general"

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert cli.main(["--no-color", "h2", "promote", "general", "--dir", str(workspace)]) == 0
    preview = capsys.readouterr().out
    assert "Preview only" in preview

    assert (
        cli.main(
            ["--no-color", "h2", "promote", "general", "--dir", str(workspace), "--write", "--envelope"]
        )
        == 0
    )
    promoted = _envelope(capsys.readouterr().out)
    assert promoted["ok"] is True
    memory = workspace / ".nexus" / "memory.md"
    assert memory.is_file()
    assert "prove the failing test first" in memory.read_text(encoding="utf-8")


def test_evolve_harness_scope_compose_and_mode(tmp_path: Path, capsys) -> None:
    cli = _load_cli_module()
    rc = cli.main(
        [
            "--no-color",
            "evolve",
            "--scope", "harness",
            "--compose",
            "--mode", "parallel",
            "--dry-run",
            "--rounds", "1",
            "--sim", str(tmp_path / "sim.json"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "EVOLVE |" in out


def test_agent_mode_and_plan_flags_reach_execute_route(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    cli = _load_cli_module()
    seen: list[str] = []

    def _fake_execute_route(*_args, **kwargs):
        seen.append(kwargs.get("agent_mode", "missing"))
        return ExecutionResult(
            "tr_plan01", "sp", "code", "opencode", "mock", "FREE", "DONE", "ok"
        )

    monkeypatch.setattr(cli, "execute_route", _fake_execute_route)
    events_file = tmp_path / "events.jsonl"

    rc = cli.main(
        [
            "--no-color", "--events-file", str(events_file),
            "--agent-mode", "plan",
            "run", "--dry-run", "-r", "code", "Check files",
        ]
    )
    assert rc == 0
    assert seen[-1] == "plan"

    rc = cli.main(
        [
            "--no-color", "--events-file", str(events_file),
            "--plan",
            "run", "--dry-run", "-r", "code", "Check files",
        ]
    )
    assert rc == 0
    assert seen[-1] == "plan"
    capsys.readouterr()


def test_doctor_clean_stale_resets_shadow_prunes_events_and_removes_locks(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    cli = _load_cli_module()
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(cli, "validate_routes", lambda *a, **k: (True, []))
    monkeypatch.setattr(cli, "probe_local_endpoints", lambda *a, **k: {})

    shadow = tmp_path / "shadow_decisions.jsonl"
    shadow.write_text('{"agreed": false}\n{"agreed": false}\n', encoding="utf-8")
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(f'{{"i":{i}}}' for i in range(1500)) + "\n", encoding="utf-8")
    state = tmp_path / "state"
    state.mkdir()
    (state / "BOARD.lock").write_bytes(b"")
    (state / "live.lock").write_text("held", encoding="utf-8")

    monkeypatch.setenv("NEXUS_SHADOW_PATH", str(shadow))
    monkeypatch.setenv("NEXUS_STATE_DIR", str(state))

    rc = cli.main(
        [
            "--no-color", "--events-file", str(events),
            "doctor", "--clean-stale", "--sim", str(tmp_path / "sim.json"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "shadow reset" in out
    assert "events pruned: 1500 -> 1000 lines" in out
    assert shadow.read_text(encoding="utf-8") == ""
    assert len(events.read_text(encoding="utf-8").splitlines()) == 1000
    assert not (state / "BOARD.lock").exists()
    assert (state / "live.lock").exists()


def test_tui_receives_agent_mode(monkeypatch, capsys) -> None:
    cli = _load_cli_module()
    import nexus.tui as tui_pkg

    seen: list[dict] = []

    def _fake_tui(**kwargs):
        seen.append(kwargs)
        return 0

    monkeypatch.setattr(tui_pkg, "run_tui", _fake_tui)
    assert cli.main(["--dry-run", "--plan", "tui"]) == 0
    assert seen[-1]["agent_mode"] == "plan"
    capsys.readouterr()


def test_repl_slash_plan_build_harness_skills_and_skill(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    cli = _load_cli_module()
    commands = iter(
        ["/plan", "/build", "/harness", "/skills", "/skill tdd-workflow", "/quit"]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(commands))
    monkeypatch.setattr(cli, "_setup_readline", lambda keys: None)

    rc = cli.run_repl(
        events_path=tmp_path / "events.jsonl", color=False, dry_run=True
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "Agent mode -> plan" in out
    assert "Agent mode -> build" in out
    assert "NEXUS HARNESS" in out
    assert "tdd-workflow" in out
    assert "# TDD workflow" in out
