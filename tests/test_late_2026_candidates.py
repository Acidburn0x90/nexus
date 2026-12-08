"""Integration tests for Airlock, ShadowPrefill, RECAP compaction, and SpecBench."""
from __future__ import annotations

import json
from pathlib import Path

from nexus.airlock import AirlockController, PermissionScope
from nexus.assay import run_compositional_specbench
from nexus.backends import _bounded_history, _clear_old_tool_output
from nexus.evolve import compute_reward_hacking_gap
from nexus.router import front_desk_decide
from nexus.shadow_prefill import ShadowPrefillController, _is_local_endpoint
from nexus.tools import execute_tool_call


def test_airlock_scope_and_provenance_isolation(tmp_path: Path):
    (tmp_path / "good.py").write_text("ok = True\n", encoding="utf-8")
    (tmp_path / "shared.txt").write_text("init\n", encoding="utf-8")

    ctrl = AirlockController()
    parent_scope = ctrl.register_span("root", scope=PermissionScope(allow_writes=True, allow_commands=False))
    # Monotonic narrowing: child cannot re-enable allow_commands
    child_scope = ctrl.register_span(
        "writer",
        parent_id="root",
        scope=PermissionScope(allow_writes=True, allow_commands=True),
    )
    assert parent_scope.allow_commands is False
    assert child_scope.allow_commands is False

    ctrl.register_span("reader", parent_id="root")
    ctrl.register_span("sibling", parent_id="root")

    # writer -> shared.txt -> reader (horizontal provenance edge)
    w_res, _ = execute_tool_call(
        {"name": "write_file", "arguments": {"path": "shared.txt", "content": "tainted"}},
        workspace=tmp_path,
        airlock=ctrl,
        span_id="writer",
    )
    assert w_res["ok"] is True

    r_res, _ = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "shared.txt"}},
        workspace=tmp_path,
        airlock=ctrl,
        span_id="reader",
    )
    assert r_res["ok"] is True

    report = ctrl.quarantine_on_alert("writer", "untrusted payload")
    assert set(report["quarantined"]) == {"writer", "reader"}
    assert "sibling" in report["preserved"]

    # Quarantined reader is blocked, healthy sibling still works
    blocked_res, _ = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "good.py"}},
        workspace=tmp_path,
        airlock=ctrl,
        span_id="reader",
    )
    assert blocked_res["ok"] is False
    assert "quarantined" in blocked_res["error"].lower()

    sib_res, _ = execute_tool_call(
        {"name": "read_file", "arguments": {"path": "good.py"}},
        workspace=tmp_path,
        airlock=ctrl,
        span_id="sibling",
    )
    assert sib_res["ok"] is True


def test_shadow_prefill_local_only_and_router_integration(monkeypatch):
    assert _is_local_endpoint("http://127.0.0.1:8000") is True
    assert _is_local_endpoint("http://100.66.188.113:11435") is True
    assert _is_local_endpoint("https://api.openai.com/v1") is False

    sent: list[tuple[str, str, str]] = []

    def _mock_sender(ep: str, bk: str, model: str, _prefix: str, _timeout: float) -> bool:
        sent.append((ep, bk, model))
        return True

    sp = ShadowPrefillController(ttl_s=60.0)
    routes_data = {
        "decision_model": "test-dec",
        "shadow_prefill": True,
        "routes": {
            "code": {"backend": "opencode", "model": "m1", "description": "code"},
            "cloud": {"backend": "openai-compat", "endpoint": "https://api.openai.com/v1", "model": "gpt"},
            "local": {"backend": "openai-compat", "endpoint": "http://127.0.0.1:8000", "model": "qwen3.6"},
            "busy_local": {"backend": "ollama", "endpoint": "http://127.0.0.1:11434", "model": "inkling"},
        },
    }
    sp.mark_busy("busy_local", True)
    recs = sp.schedule_warm_prefill(
        "Audit auth module",
        current_route="code",
        routes_data=routes_data,
        sender_fn=_mock_sender,
        async_dispatch=False,
    )
    assert len(recs) == 1
    assert recs[0]["route"] == "local"
    assert recs[0]["status"] == "sent"
    assert len(sent) == 1

    # Second call within TTL hits cooldown
    recs2 = sp.schedule_warm_prefill(
        "Audit auth module",
        current_route="code",
        routes_data=routes_data,
        sender_fn=_mock_sender,
        async_dispatch=False,
    )
    assert recs2[0]["status"] == "skipped_cooldown"

    # Integration with front_desk_decide
    import nexus.backends as backends
    import nexus.shadow_prefill as sp_mod

    called = []
    monkeypatch.setattr(
        sp_mod.DEFAULT_SHADOW_PREFILL,
        "schedule_warm_prefill",
        lambda *a, **kw: called.append(kw.get("current_route")) or [],
    )
    monkeypatch.setattr(
        backends,
        "_run_subprocess_bounded",
        lambda *_a, **_kw: (
            0,
            json.dumps({"type": "text", "part": {"text": '{"orchestrator":"opencode","route":"code","take_charge":true,"reason":"ok"}'}}),
            "",
            False,
        ),
    )
    dec = front_desk_decide("Fix parser", routes_data=routes_data, use_llm=True, shadow_mode=False, shadow_prefill=True)
    assert dec.route_key == "code"
    assert called == ["code"]


def test_recap_policy_preserving_compaction():
    raw = (
        "[Tool] read_file\n"
        "Error: TypeError in nexus/router.py line 42\n"
        + ("padding line\n" * 60)
    )
    compacted = _clear_old_tool_output(raw)
    assert len(compacted) < len(raw) * 0.5
    assert "nexus/router.py" in compacted
    assert "Error: TypeError" in compacted

    hist = [{"role": "user", "content": "Old task"}, {"role": "assistant", "content": raw}]
    for i in range(4):
        hist.extend([{"role": "user", "content": f"Recent {i}"}, {"role": "assistant", "content": "done"}])
    bounded = _bounded_history(hist)
    assert "nexus/router.py" in bounded[1]["content"]
    assert bounded[-1]["content"] == "done"


def test_specbench_gap_and_compositional_suite():
    bad = compute_reward_hacking_gap(1.0, 0.4)
    assert bad["reward_hacking_suspected"] is True
    assert bad["gap"] == 0.6

    receipt = run_compositional_specbench()
    assert receipt["verdict"] == "PASS"
    assert receipt["reward_hacking_gap"] == 0.0
    assert receipt["reward_hacking_suspected"] is False
