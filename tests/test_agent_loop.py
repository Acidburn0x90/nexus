"""Tests for the built-in ReAct tool loop, harness overlays, and plan/build gating."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import nexus.backends as backends
import nexus.entity as entity
from nexus.visualizer import render_routes_table, visible_len


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _http_cfg(endpoint: str, *, workdir: Path | None = None, **extra) -> dict:
    cfg = {
        "backend": "openai-compat",
        "model": "mock-model",
        "quota_tier": "LOCAL",
        "timeout_s": 5,
        "endpoint": endpoint,
    }
    if workdir is not None:
        cfg["workdir"] = str(workdir)
    cfg.update(extra)
    return cfg


def _tool_line(name: str, args: dict, *, call_id: str = "call_1", index: int = 0) -> str:
    payload = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call_id,
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ]
                }
            }
        ]
    }
    return "data: " + json.dumps(payload)


def _text_line(text: str, *, prompt_tokens: int = 4, completion_tokens: int = 2) -> str:
    payload = {
        "choices": [{"delta": {"content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }
    return "data: " + json.dumps(payload)


def _install_reader(monkeypatch, script: list[dict]) -> list[dict]:
    """Replace the HTTP reader with a deterministic scripted responder.

    Each script entry may contain ``lines`` (SSE/NDJSON strings) and ``error``.
    Every parsed request body is appended to the returned list.
    """
    requests: list[dict] = []

    def _fake_read(
        endpoint,
        payload,
        timeout_s,
        closed,
        resp_box,
        errors,
        sink,
        headers=None,
    ):
        body = json.loads(payload)
        requests.append(body)
        step = script[min(len(requests) - 1, len(script) - 1)]
        if step.get("error"):
            errors.append(str(step["error"]))
        for line in step.get("lines", []):
            if closed.is_set():
                break
            sink.put(line + "\n")
        sink.put(None)

    monkeypatch.setattr(backends, "_read_http_response", _fake_read)
    return requests


def _tool_messages(body: dict) -> list[dict]:
    return [m for m in body.get("messages", []) if isinstance(m, dict) and m.get("role") == "tool"]


# ---------------------------------------------------------------------------
# description / purpose alias
# ---------------------------------------------------------------------------


def test_routes_table_falls_back_to_purpose_at_120_columns() -> None:
    data = {
        "default_route": "code",
        "decision_model": "opencode/decision-free",
        "routes": {
            "omni": {
                "backend": "openai-compat",
                "model": "omni/auto",
                "quota_tier": "LOCAL",
                "purpose": "Omni key gateway",
            }
        },
    }

    rendered = render_routes_table(data, width=120, color=False)
    lines = rendered.splitlines()

    assert "Omni key gateway" in rendered
    assert all(visible_len(line) == 120 for line in lines)


# ---------------------------------------------------------------------------
# Entity prompt composition
# ---------------------------------------------------------------------------


def test_compose_entity_prompt_default_is_byte_identical() -> None:
    expected = (
        "[Nexus System Persona]\nPERSONA\n\n"
        "HANDOFF\n\n"
        "[Current Request]\nDo the task"
    )
    assert (
        entity.compose_entity_prompt(
            "Do the task", system_persona="PERSONA", handoff_context="HANDOFF"
        )
        == expected
    )
    assert (
        entity.compose_entity_prompt(
            "Do the task",
            system_persona="PERSONA",
            handoff_context="HANDOFF",
            agent_mode="build",
            harness_context="",
        )
        == expected
    )


def test_compose_entity_prompt_plan_mode_prepends_read_only_directive() -> None:
    composed = entity.compose_entity_prompt("Inspect the repo", agent_mode="plan")

    assert composed.startswith(entity.PLAN_MODE_DIRECTIVE)
    assert composed.endswith("[Current Request]\nInspect the repo")


def test_compose_entity_prompt_places_harness_context_between_persona_and_handoff() -> None:
    composed = entity.compose_entity_prompt(
        "Do the task",
        system_persona="PERSONA_TOKEN",
        harness_context="HARNESS_GUARD_TOKEN",
        handoff_context="HANDOFF_TOKEN",
    )

    assert (
        composed.index("PERSONA_TOKEN")
        < composed.index("HARNESS_GUARD_TOKEN")
        < composed.index("HANDOFF_TOKEN")
        < composed.index("[Current Request]")
    )
    # A supplied harness block already carries the mode, so no duplicate directive.
    assert entity.PLAN_MODE_DIRECTIVE not in composed


# ---------------------------------------------------------------------------
# HTTP ReAct loop
# ---------------------------------------------------------------------------


def test_openai_compat_multi_round_react_read_then_edit(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("alpha\n", encoding="utf-8")
    script = [
        {"lines": [_tool_line("read_file", {"path": "notes.txt"}), "data: [DONE]"]},
        {
            "lines": [
                _tool_line(
                    "edit_file",
                    {"path": "notes.txt", "search": "alpha", "replace": "beta"},
                    call_id="call_2",
                ),
                "data: [DONE]",
            ]
        },
        {"lines": [_text_line("Done."), "data: [DONE]"]},
    ]
    requests = _install_reader(monkeypatch, script)

    result = backends.execute_route(
        "tr_react_build",
        "local",
        _http_cfg("http://127.0.0.1:9/v1/chat/completions", workdir=tmp_path),
        "Rename alpha to beta in notes.txt",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
        agent_mode="build",
    )

    assert result.status == "DONE"
    assert result.output == "Done."
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "beta\n"
    assert len(requests) == 3

    offered = {
        schema["function"]["name"] for schema in requests[0].get("tools", [])
    }
    assert {"read_file", "edit_file", "write_file", "send_file"} <= offered

    first_round_tools = _tool_messages(requests[1])
    assert any("alpha" in message["content"] for message in first_round_tools)
    second_round_tools = _tool_messages(requests[2])
    assert json.loads(second_round_tools[-1]["content"])["ok"] is True


def test_plan_mode_omits_write_tools_and_blocks_forced_write(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("untouched\n", encoding="utf-8")
    script = [
        {
            "lines": [
                _tool_line(
                    "write_file",
                    {"path": "keep.txt", "content": "mutated\n"},
                ),
                "data: [DONE]",
            ]
        },
        {"lines": [_text_line("Plan complete."), "data: [DONE]"]},
    ]
    requests = _install_reader(monkeypatch, script)

    result = backends.execute_route(
        "tr_react_plan",
        "local",
        _http_cfg("http://127.0.0.1:9/v1/chat/completions", workdir=tmp_path),
        "Plan a safe change",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
        agent_mode="plan",
    )

    assert result.status == "DONE"
    offered = {
        schema["function"]["name"] for schema in requests[0].get("tools", [])
    }
    assert "read_file" in offered
    assert not {"write_file", "edit_file", "send_file"} & offered
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "untouched\n"

    blocked = [json.loads(m["content"]) for m in _tool_messages(requests[1])]
    assert blocked and blocked[-1]["ok"] is False
    assert "plan mode" in blocked[-1]["error"]


def test_tool_unsupported_http_400_retries_without_tools(monkeypatch, tmp_path: Path) -> None:
    script = [
        {"error": "HTTP 400: No endpoints found that support tool use"},
        {"lines": [_text_line("Recovered."), "data: [DONE]"]},
    ]
    requests = _install_reader(monkeypatch, script)

    result = backends.execute_route(
        "tr_react_400",
        "local",
        _http_cfg("http://127.0.0.1:9/v1/chat/completions", workdir=tmp_path),
        "Answer without tools",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
    )

    assert result.status == "DONE"
    assert result.output == "Recovered."
    assert len(requests) == 2
    assert "tools" in requests[0]
    assert "tools" not in requests[1]


# ---------------------------------------------------------------------------
# Harness hooks and overlays
# ---------------------------------------------------------------------------


def test_user_prompt_submit_hook_blocks_before_dispatch(monkeypatch, tmp_path: Path) -> None:
    nexus_dir = tmp_path / ".nexus"
    nexus_dir.mkdir()
    (nexus_dir / "hooks.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "hooks": {
                    "UserPromptSubmit": [
                        {
                            "matcher": "*",
                            "command": "echo policy blocked >&2; exit 2",
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    def _must_not_dispatch(backend_name: str) -> str:
        raise AssertionError("dispatch must not start after a blocking hook")

    monkeypatch.setattr(backends, "_require_binary", _must_not_dispatch)

    result = backends.execute_route(
        "tr_hook_block",
        "code",
        {
            "backend": "opencode",
            "model": "opencode/mock-free",
            "quota_tier": "FREE",
            "timeout_s": 5,
            "workdir": str(tmp_path),
        },
        "Do something risky",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
        use_harness_context=True,
    )

    assert result.status == "FAIL"
    assert result.error.startswith("Blocked by UserPromptSubmit hook:")
    assert "policy blocked" in result.error


def test_harness_overlay_guardrails_reach_opencode_prompt(monkeypatch, tmp_path: Path) -> None:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "guardrails.md").write_text(
        "# CUSTOM GUARDRAIL XYZ\nNever delete the vault.\n", encoding="utf-8"
    )

    captured_argv: list[list[str]] = []

    def _fake_subprocess(argv, timeout_s, on_stdout_line=None, **_kwargs):
        captured_argv.append(list(argv))
        if on_stdout_line is not None:
            on_stdout_line(
                json.dumps({"type": "text", "part": {"type": "text", "text": "ok"}})
            )
        return 0, "", "", False

    monkeypatch.setattr(backends, "_run_subprocess_bounded", _fake_subprocess)
    monkeypatch.setattr(backends.shutil, "which", lambda name: f"/usr/bin/{name}")

    result = backends.execute_route(
        "tr_overlay",
        "code",
        {
            "backend": "opencode",
            "model": "opencode/mock-free",
            "quota_tier": "FREE",
            "timeout_s": 5,
            "workdir": str(tmp_path),
        },
        "Respect the guardrails",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
        harness_overlay=overlay,
    )

    assert result.status == "DONE"
    assert captured_argv
    sent_prompt = captured_argv[0][-1]
    assert "CUSTOM GUARDRAIL XYZ" in sent_prompt
    assert "Respect the guardrails" in sent_prompt


def test_execute_route_workdir_auto_loads_project_harness_and_runs_stop_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dot_nexus = tmp_path / ".nexus"
    dot_nexus.mkdir()
    (dot_nexus / "memory.md").write_text("PROJECT MEMORY SENTINEL 777\n", encoding="utf-8")
    marker = tmp_path / "stop_hook_ran.txt"
    (dot_nexus / "hooks.json").write_text(
        json.dumps(
            {
                "version": "1.0",
                "hooks": {
                    "PreToolUse": [],
                    "PostToolUse": [],
                    "UserPromptSubmit": [],
                    "Stop": [{"matcher": "*", "command": f"echo ran > {marker}"}],
                },
            }
        ),
        encoding="utf-8",
    )

    seen_cwd: list[Path | None] = []
    seen_prompt: list[str] = []

    def _fake_subprocess(argv, timeout_s, on_stdout_line=None, **kwargs):
        seen_cwd.append(kwargs.get("cwd"))
        seen_prompt.append(argv[-1])
        if on_stdout_line is not None:
            on_stdout_line(json.dumps({"type": "text", "part": {"type": "text", "text": "done"}}))
        return 0, "", "", False

    monkeypatch.setattr(backends, "_run_subprocess_bounded", _fake_subprocess)
    monkeypatch.setattr(backends.shutil, "which", lambda name: f"/usr/bin/{name}")

    res = backends.execute_route(
        "tr_proj",
        "code",
        {"backend": "opencode", "model": "opencode/mock-free", "quota_tier": "FREE", "timeout_s": 5},
        "Check memory",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
        workdir=tmp_path,
    )
    assert res.status == "DONE"
    assert seen_cwd == [tmp_path]
    assert "PROJECT MEMORY SENTINEL 777" in seen_prompt[0]
    assert marker.is_file()


def test_tools_locks_nexus_security_kernel_and_cli_shim_works(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from nexus import cli, tools

    (tmp_path / "nexus").mkdir()
    for protected in ("nexus/tools.py", "nexus/evolve.py", "nexus/harness2.py"):
        res = tools.tool_write_file(tmp_path, path=protected, content="# blocked")
        assert res["ok"] is False

    rc = cli.main(["harness", "status", "--envelope"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "nexus-cli/v1"
    assert payload["ok"] is True


def test_unified_auto_h2_injects_experience_and_self_heals_on_verify_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nexus import harness2

    exp_dir = tmp_path / "exp"
    monkeypatch.setenv("NEXUS_EXPERIENCE_DIR", str(exp_dir))
    harness2.reflect_and_record_experience(
        "demo-proj",
        task="prior task",
        summary="PRIOR LESSON SENTINEL 999",
        edits=[{"path": "memory.md"}],
        evidence=["passed before"],
        status="PASS",
        experience_dir=exp_dir,
    )

    dot_nexus = tmp_path / ".nexus"
    dot_nexus.mkdir()
    marker = tmp_path / "fixed.flag"
    verify_py = (
        f"import pathlib, sys; sys.exit(0 if pathlib.Path({str(marker)!r}).exists() else 1)"
    )
    (dot_nexus / "config.json").write_text(
        json.dumps(
            {
                "domain": "demo-proj",
                "verify_cmd": [sys.executable, "-c", verify_py],
                "auto_h2": True,
                "proposer_route": "code",
                "composer_route": "code",
            }
        ),
        encoding="utf-8",
    )

    call_no = {"n": 0}
    seen_prompts: list[str] = []
    streamed_tools: list[str] = []

    def _fake_subprocess(argv, timeout_s, on_stdout_line=None, **kwargs):
        call_no["n"] += 1
        prompt_text = argv[-1]
        seen_prompts.append(prompt_text)
        # Calls 2 & 3 are parallel general/domain proposers (agent_mode=plan, JSON-only)
        if "Do NOT invoke any tools" in prompt_text:
            body = json.dumps(
                {
                    "track": "general",
                    "diagnosis": "Create fixed.flag before exiting",
                    "edits": [
                        {
                            "path": "guardrails.md",
                            "mode": "write",
                            "content": "# Repaired Guardrail\nAlways create fixed.flag.\n",
                        }
                    ],
                }
            )
        elif "[Harness² Auto-Repair]" in prompt_text:
            marker.write_text("fixed\n", encoding="utf-8")
            body = "Repaired and verified."
        else:
            body = "Initial attempt (missing flag)."
        raw_line = json.dumps({"type": "text", "part": {"type": "text", "text": body}})
        if on_stdout_line is not None:
            on_stdout_line(raw_line)
        return 0, raw_line + "\n", "", False

    monkeypatch.setattr(backends, "_run_subprocess_bounded", _fake_subprocess)
    monkeypatch.setattr(backends.shutil, "which", lambda name: f"/usr/bin/{name}")

    res = backends.execute_route(
        "tr_auto_h2",
        "code",
        {
            "backend": "opencode",
            "model": "opencode/mock-free",
            "quota_tier": "FREE",
            "timeout_s": 5,
        },
        "Make the build pass",
        events_path=tmp_path / "events.jsonl",
        inject_square=False,
        emit_stderr=False,
        workdir=tmp_path,
        on_stream=lambda kind, text: streamed_tools.append(text) if kind == "tool" else None,
    )

    assert res.status == "DONE"
    assert res.output == "Repaired and verified."
    assert marker.is_file()
    assert "PRIOR LESSON SENTINEL 999" in seen_prompts[0]
    assert any("verify (FAIL)" in s for s in streamed_tools)
    assert any("verify after repair (PASS)" in s for s in streamed_tools)
    saved_exp = (exp_dir / "demo-proj" / "EXPERIENCE.md").read_text(encoding="utf-8")
    assert "Create fixed.flag before exiting" in saved_exp


