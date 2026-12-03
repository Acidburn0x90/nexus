"""Harness² (arXiv:2610.14224) two-level recursion + contrastive Assay tests."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from nexus.assay import build_assay_receipt
from nexus.harness2 import (
    H2RunLedger,
    ProbeResult,
    _domain_slug,
    _overlay_symlink_escape,
    _parse_json_object,
    _run_verify_cmd,
    apply_overlay_edits,
    build_contrastive_composer_prompt,
    build_h2_proposer_prompt,
    list_experience_domains,
    load_domain_experience,
    promote_experience,
    read_overlay_files,
    reflect_and_record_experience,
    render_experience_summary,
    render_h2_summary,
    run_h2_task,
    validate_overlay_edit_path,
)
from nexus.visualizer import visible_len


def _run_dict(output: str, **overrides) -> dict:
    base = {
        "output": output,
        "status": "DONE",
        "tokens_in": 100,
        "tokens_out": 40,
        "elapsed_ms": 4,
        "tool_calls": 1,
        "thinking": "",
        "error": "",
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Requirement 1: contrastive Assay receipts
# ---------------------------------------------------------------------------


def test_assay_contrastive_status() -> None:
    stages_ok = [{"name": "verify", "passed": True, "detail": "exit 0"}]

    classic = build_assay_receipt("payload", ideal_state="clean", stages=stages_ok)
    assert classic["status"] == "PASS"
    assert classic["contrastive"] is False

    contra = build_assay_receipt("payload", ideal_state="clean", stages=stages_ok, contrastive=True)
    assert contra["status"] == "CONTRASTIVE_PASS"
    assert contra["contrastive"] is True
    assert contra["subject_sha256"] == classic["subject_sha256"]

    # failing / erroring / empty stages never become contrastive passes
    assert (
        build_assay_receipt("p", ideal_state="i", stages=[{"name": "v", "passed": False}], contrastive=True)[
            "status"
        ]
        == "FAIL"
    )
    assert (
        build_assay_receipt(
            "p", ideal_state="i", stages=[{"name": "v", "passed": True, "error": "boom"}], contrastive=True
        )["status"]
        == "FAIL"
    )
    empty = build_assay_receipt("p", ideal_state="i", stages=[], contrastive=True)
    assert empty["status"] == "UNMEASURED" and empty["contrastive"] is True

    # default behavior is byte-identical to the pre-contrastive contract
    assert build_assay_receipt("p", ideal_state="i", stages=[{"name": "v", "passed": False}])["status"] == "FAIL"
    assert build_assay_receipt("p", ideal_state="i", stages=[])["status"] == "UNMEASURED"


# ---------------------------------------------------------------------------
# Overlay path validation, reads, materialization
# ---------------------------------------------------------------------------


def test_validate_overlay_edit_path() -> None:
    allowed = (
        "guardrails.md",
        "system_prompt.md",
        "tool_guidance.md",
        "memory.md",
        "skills/x/SKILL.md",
        "skills/x.md",
        "scripts/check.sh",
        "scripts/check.py",
    )
    for path in allowed:
        ok, reason = validate_overlay_edit_path(path)
        assert ok, f"{path} should be editable ({reason})"

    rejected = (
        "",
        "   ",
        "hooks.json",
        "skills/hooks.json",
        "../escape.md",
        "../../etc/passwd",
        "/etc/passwd",
        "a/../b.md",
        "skills",
        "scripts",
        "skills/a/b.md",
        "skills/a/SKILL.md/x",
        "scripts/x.txt",
        "scripts/a/b.sh",
        "notes.md",
        "memory\x00.md",
        "memory.md/x",
        "\\etc\\passwd",
    )
    for path in rejected:
        ok, reason = validate_overlay_edit_path(path)
        assert not ok, f"{path!r} must be rejected"
        assert reason, "rejections carry a reason"


def test_read_overlay_files_skips_locked_and_symlinks(tmp_path: Path) -> None:
    base = tmp_path / "harness-base"
    (base / "scripts").mkdir(parents=True)
    (base / "memory.md").write_text("base memory\n", encoding="utf-8")
    (base / "hooks.json").write_text('{"hooks": true}\n', encoding="utf-8")
    (base / "notes.md").write_text("not editable\n", encoding="utf-8")
    (base / "scripts" / "check.sh").write_text("#!/bin/sh\ntrue\n", encoding="utf-8")
    os.symlink("/etc/passwd", base / "evil.md")

    files = read_overlay_files(base)
    assert set(files) == {"memory.md", "scripts/check.sh"}
    assert files["memory.md"] == "base memory\n"
    assert read_overlay_files(tmp_path / "missing-dir") == {}


def test_apply_overlay_edits_guards_and_locks(tmp_path: Path) -> None:
    base = tmp_path / "harness-base"
    (base / "skills").mkdir(parents=True)
    (base / "memory.md").write_text("base memory\n", encoding="utf-8")
    (base / "hooks.json").write_text('{"hooks": true}\n', encoding="utf-8")
    (base / "skills" / "util.md").write_text("util skill\n", encoding="utf-8")
    os.symlink("/etc/passwd", base / "evil.md")

    edits = [
        {"path": "guardrails.md", "mode": "write", "content": "# guardrails v1\n"},
        {"path": "memory.md", "mode": "replace", "search": "base", "replace": "improved"},
    ]
    overlay, errors = apply_overlay_edits(base, edits)
    try:
        assert errors == []
        assert (overlay / "memory.md").read_text(encoding="utf-8") == "improved memory\n"
        assert (overlay / "guardrails.md").read_text(encoding="utf-8") == "# guardrails v1\n"
        assert (overlay / "skills" / "util.md").read_text(encoding="utf-8") == "util skill\n"
        assert not (overlay / "hooks.json").exists()  # locked: never enters an overlay
        assert not (overlay / "evil.md").exists()  # symlinks are never copied
    finally:
        shutil.rmtree(overlay)

    bad_edits = [
        {"path": "hooks.json", "mode": "write", "content": "{}"},  # locked
        {"path": "../escape.md", "mode": "write", "content": "x"},  # escape
        {"path": "/etc/passwd", "mode": "write", "content": "x"},  # absolute
        {"path": "memory.md", "mode": "replace", "search": "MISSING", "replace": "y"},  # no match
        {"path": "memory.md", "mode": "write", "content": "z" * (65 * 1024)},  # > 64 KiB
        {"path": "new.md", "mode": "bogus", "content": "x"},  # bad mode
        {"path": "newer.md", "mode": "write", "content": 42},  # non-string content
        "not-an-object",
    ]
    overlay2, errors2 = apply_overlay_edits(base, bad_edits)
    try:
        assert len(errors2) == 8
        assert (overlay2 / "memory.md").read_text(encoding="utf-8") == "base memory\n"
        assert not (overlay2 / "new.md").exists()
        assert not (overlay2 / "newer.md").exists()
    finally:
        shutil.rmtree(overlay2)

    # a missing base dir still yields a usable overlay
    overlay3, errors3 = apply_overlay_edits(tmp_path / "no-such-base", [{"path": "memory.md", "mode": "write", "content": "m"}])
    try:
        assert errors3 == []
        assert (overlay3 / "memory.md").read_text(encoding="utf-8") == "m"
    finally:
        shutil.rmtree(overlay3)


def test_overlay_symlink_escape_guard(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    os.symlink("/etc", tmp_path / "linked")
    assert _overlay_symlink_escape(tmp_path, tmp_path / "linked" / "x") is True
    assert _overlay_symlink_escape(tmp_path, tmp_path / "linked") is True
    assert _overlay_symlink_escape(tmp_path, tmp_path / "real" / "x.md") is False


# ---------------------------------------------------------------------------
# Resilient parsing & deterministic verification
# ---------------------------------------------------------------------------


def test_parse_json_object_resilient() -> None:
    assert _parse_json_object('{"a": 1}')["a"] == 1
    assert _parse_json_object('prose\n```json\n{"b": 2}\n```\ntrailing')["b"] == 2
    assert _parse_json_object('``` \n{"c": 3}\n``` ')["c"] == 3
    assert _parse_json_object('leading text {"c": {"d": 3}} trailing')["c"]["d"] == 3
    with pytest.raises(ValueError):
        _parse_json_object("")
    with pytest.raises(ValueError):
        _parse_json_object("no json object here at all")


def test_run_verify_cmd_behavior(tmp_path: Path) -> None:
    ok, detail = _run_verify_cmd(["true"], tmp_path)
    assert ok is True and detail == ""
    ok_none, _ = _run_verify_cmd([], tmp_path)
    assert ok_none is True

    bad, detail = _run_verify_cmd(["false"], tmp_path)
    assert bad is False and "exit" in detail

    missing, detail = _run_verify_cmd(["definitely-not-a-real-binary-xyz"], tmp_path)
    assert missing is False and "start" in detail

    timed_out, detail = _run_verify_cmd(["sleep", "3"], tmp_path, timeout_s=1)
    assert timed_out is False and "timed out" in detail


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def test_prompt_builders() -> None:
    reference = ProbeResult(
        label="reference",
        track="general",
        output="ref output with \x1b[31mansi\x1b[0m",
        status="DONE",
        tool_calls=3,
        tokens_in=50,
        tokens_out=20,
        verify_ok=False,
        verify_detail="exit 3: assertion failed",
    )
    files = {"memory.md": "base memory content"}

    gen = build_h2_proposer_prompt(
        "do the thing",
        files,
        reference,
        track="general",
        domain="python",
        experience_md="## Lesson 2026 [PASS]",
        step=2,
    )
    assert "General Harness Editor" in gen
    assert "tool misuse" in gen
    assert "base memory content" in gen
    assert "ref output with ansi" in gen  # ANSI stripped in excerpts
    assert "exit 3: assertion failed" in gen
    assert "## Lesson 2026 [PASS]" in gen
    assert "Proposal slot: 2" in gen
    assert "hooks.json" in gen and '"edits"' in gen
    assert '"track": "general"' in gen

    dom = build_h2_proposer_prompt("do the thing", files, reference, track="domain", domain="python")
    assert "Domain-Specific Harness Editor" in dom
    assert "'python'" in dom
    assert "schema/output contracts" in dom
    assert '"track": "domain"' in dom

    probe = ProbeResult(
        label="probe-general-1",
        track="general",
        edits=[{"path": "memory.md", "mode": "write", "content": "x"}],
        output="better output",
        status="DONE",
        tool_calls=1,
        tokens_out=10,
    )
    comp = build_contrastive_composer_prompt("do the thing", files, reference, [probe], domain="python")
    assert "Contrastive Composer" in comp
    assert "probe-general-1" in comp
    assert "better output" in comp
    assert "Merge non-conflicting improvements" in comp
    assert '"composed_edits"' in comp


# ---------------------------------------------------------------------------
# H2RunLedger budget enforcement
# ---------------------------------------------------------------------------


def test_h2_run_ledger_enforces_budget() -> None:
    ledger = H2RunLedger(max_rollouts=2, max_tokens=100)
    assert ledger.can_spend() is True
    ledger.record("reference", tokens_in=30, tokens_out=20)
    assert ledger.can_spend() is True
    ledger.record("probe", tokens_in=30, tokens_out=20)
    assert ledger.can_spend() is False  # rollout cap (2/2) and token cap (100/100) both hit

    snap = ledger.to_dict()
    assert snap["rollouts"] == 2
    assert snap["max_rollouts"] == 2
    assert snap["tokens_in"] == 60
    assert snap["tokens_out"] == 40
    assert snap["max_tokens"] == 100
    assert snap["budget_exhausted"] is True
    assert [row["stage"] for row in snap["stages"]] == ["reference", "probe"]

    token_only = H2RunLedger(max_rollouts=99, max_tokens=10)
    token_only.record("a", tokens_in=9, tokens_out=2)
    assert token_only.can_spend() is False

    # notes spend tokens but never a rollout slot
    noter = H2RunLedger(max_rollouts=1, max_tokens=1000)
    noter.note("proposer", "meta span", tokens_in=500, tokens_out=100)
    assert noter.rollouts == 0
    assert noter.can_spend() is True
    noter.record("probe", tokens_in=100, tokens_out=100)
    assert noter.can_spend() is False
    assert noter.to_dict()["tokens_in"] == 600


# ---------------------------------------------------------------------------
# run_h2_task: dry run
# ---------------------------------------------------------------------------


def test_run_h2_task_dry_run(tmp_path: Path) -> None:
    calls: list[tuple] = []

    def runner(role, route, prompt, overlay_dir):
        calls.append((role, route, prompt, overlay_dir))
        return _run_dict("never called")

    exp_dir = tmp_path / "exp"
    result = run_h2_task(
        "stabilize the flaky parser test",
        workspace=tmp_path,
        domain="python",
        budget_k=2,
        mode="parallel",
        dry_run=True,
        runner_fn=runner,
        experience_dir=exp_dir,
    )

    assert calls == []  # no backend calls in dry-run
    assert result["dry_run"] is True
    assert result["ok"] is True
    assert result["config_errors"] == []
    assert result["adopted"] is False
    assert result["probes"] == []
    assert result["composed_probe"] is None
    assert result["assay_receipt"]["status"] == "UNMEASURED"
    assert result["assay_receipt"]["contrastive"] is True  # verify_cmd is None
    assert not exp_dir.exists()  # no EXPERIENCE.md writes
    assert result["experience_path"] is None

    previews = result["prompt_previews"]
    assert "General Harness Editor" in previews["proposer_general"]
    assert "Domain-Specific Harness Editor" in previews["proposer_domain"]
    assert "Contrastive Composer" in previews["composer"]

    # config validation without an injected runner: repo routes are all known
    result_no_runner = run_h2_task("t", workspace=tmp_path, dry_run=True, experience_dir=exp_dir)
    assert result_no_runner["ok"] is True
    assert result_no_runner["config_errors"] == []

    bad = run_h2_task(
        "t",
        workspace=tmp_path,
        dry_run=True,
        task_route="nope",
        proposer_route="nope",
        composer_route="nope",
        experience_dir=exp_dir,
    )
    assert bad["ok"] is False
    assert len(bad["config_errors"]) == 3

    # a dry-run with a deterministic verify_cmd keeps the honest PASS path
    verified = run_h2_task("t", workspace=tmp_path, dry_run=True, verify_cmd=["true"], experience_dir=exp_dir)
    assert verified["assay_receipt"]["status"] == "UNMEASURED"
    assert verified["assay_receipt"]["contrastive"] is False

    with pytest.raises(ValueError):
        run_h2_task("t", workspace=tmp_path, mode="bogus", dry_run=True)
    with pytest.raises(ValueError):
        run_h2_task("t", workspace=tmp_path, budget_k=0, dry_run=True)


# ---------------------------------------------------------------------------
# run_h2_task: parallel mode with a mocked runner
# ---------------------------------------------------------------------------


def test_run_h2_task_parallel_mocked(tmp_path: Path) -> None:
    gen_edits = [{"path": "memory.md", "mode": "write", "content": "# memory v2\n- always verify\n"}]
    dom_edits = [{"path": "guardrails.md", "mode": "write", "content": "# guardrails v2\n- never skip tests\n"}]
    composed_edits = gen_edits + dom_edits

    calls: list[dict] = []
    task_overlays: list[Path] = []

    def runner(role, route, prompt, overlay_dir):
        calls.append({"role": role, "route": route, "prompt": prompt, "overlay": overlay_dir})
        if role == "task":
            if overlay_dir is not None:
                task_overlays.append(Path(overlay_dir))
            n = sum(1 for c in calls if c["role"] == "task")
            return _run_dict(f"task output #{n}")
        if role == "proposer":
            if "Domain-Specific Harness Editor" in prompt:
                payload = {"track": "domain", "diagnosis": "d", "bottleneck": "b", "edits": dom_edits}
            else:
                payload = {"track": "general", "diagnosis": "d", "bottleneck": "b", "edits": gen_edits}
            # one proposal arrives fenced with prose to exercise resilient parsing
            return _run_dict("Sure!\n```json\n" + json.dumps(payload) + "\n```\nthanks")
        if role == "composer":
            return _run_dict(
                json.dumps(
                    {
                        "adopted": True,
                        "contrastive_score_delta": 0.5,
                        "summary": "merged general + domain wins",
                        "evidence": ["errors removed", "shorter output"],
                        "composed_edits": composed_edits,
                    }
                )
            )
        return _run_dict("", status="FAIL", error=f"unknown role {role}")

    exp_dir = tmp_path / "exp"
    result = run_h2_task(
        "Fix the flaky parser test",
        workspace=tmp_path,
        domain="python",
        budget_k=1,
        mode="parallel",
        task_route="code",
        proposer_route="free-reason",
        composer_route="reason",
        runner_fn=runner,
        experience_dir=exp_dir,
        record_experience=True,
    )

    assert result["dry_run"] is False
    assert result["mode"] == "parallel"
    assert result["budget_k"] == 1
    assert result["domain"] == "python"

    # both tracks proposed: 1 general + 1 domain, each probed once
    roles = [c["role"] for c in calls]
    assert roles.count("task") == 4  # reference + 2 probes + composed
    assert roles.count("proposer") == 2
    assert roles.count("composer") == 1
    gen_prompts = [c["prompt"] for c in calls if c["role"] == "proposer" and "General Harness Editor" in c["prompt"]]
    dom_prompts = [c["prompt"] for c in calls if c["role"] == "proposer" and "Domain-Specific Harness Editor" in c["prompt"]]
    assert len(gen_prompts) == 1 and len(dom_prompts) == 1

    # contrastive composer merged both probes into one successor
    assert result["adopted"] is True
    assert {e["path"] for e in result["composed_edits"]} == {"memory.md", "guardrails.md"}
    assert result["final_output"] == "task output #4"
    assert result["composed_probe"]["label"] == "composed"
    assert result["contrastive_summary"] == "merged general + domain wins"
    assert "errors removed" in result["evidence"]

    # honest contrastive receipt
    assert result["assay_receipt"]["status"] == "CONTRASTIVE_PASS"
    assert result["assay_receipt"]["contrastive"] is True
    assert result["ok"] is True
    assert result["final_verify_ok"] is None

    # probes recorded per track
    assert [p["track"] for p in result["probes"]] == ["general", "domain"]
    assert all(p["status"] == "DONE" for p in result["probes"])
    assert result["reference"]["label"] == "reference"
    assert result["reference"]["output"] == "task output #1"

    # temp overlay dirs are cleaned up
    assert len(task_overlays) == 3
    assert all(not p.exists() for p in task_overlays)

    # ledger: reference + 2 probes + composed = 4 rollouts, cap 8 for k=1
    assert result["ledger"]["rollouts"] == 4
    assert result["ledger"]["max_rollouts"] == 8
    assert result["ledger"]["budget_exhausted"] is False

    # Level 2: the contrastive win was distilled into EXPERIENCE.md
    exp_file = tmp_path / "exp" / "python" / "EXPERIENCE.md"
    assert Path(result["experience_path"]) == exp_file
    lesson = exp_file.read_text(encoding="utf-8")
    assert "[CONTRASTIVE_PASS]" in lesson
    assert "Fix the flaky parser test" in lesson
    assert "memory.md" in lesson and "guardrails.md" in lesson

    # the full summary is JSON-serializable
    json.dumps(result)


# ---------------------------------------------------------------------------
# run_h2_task: sequential mode carries composed edits forward
# ---------------------------------------------------------------------------


def test_run_h2_task_sequential_carries_edits_forward(tmp_path: Path) -> None:
    step1_composed = [{"path": "memory.md", "mode": "write", "content": "step1 memory\n"}]
    step2_composed = [{"path": "skills/parser/SKILL.md", "mode": "write", "content": "# parser skill\n"}]

    state = {"task": 0, "composer": 0}
    proposer_prompts: list[str] = []
    composer_prompts: list[str] = []
    task_memory_snapshots: list[str | None] = []

    def runner(role, route, prompt, overlay_dir):
        if role == "task":
            state["task"] += 1
            if overlay_dir is not None:
                mem = Path(overlay_dir) / "memory.md"
                task_memory_snapshots.append(mem.read_text(encoding="utf-8") if mem.exists() else None)
            return _run_dict(f"task-out-{state['task']}")
        if role == "proposer":
            proposer_prompts.append(prompt)
            step = 1 if "Proposal slot: 1" in prompt else 2
            is_domain = "Domain-Specific Harness Editor" in prompt
            if step == 1:
                edits = [{"path": "guardrails.md", "mode": "write", "content": "g1"}]
            else:
                edits = [{"path": "scripts/check.py", "mode": "write", "content": "print('ok')\n"}]
            return _run_dict(
                json.dumps({"track": "domain" if is_domain else "general", "diagnosis": "d", "bottleneck": "b", "edits": edits})
            )
        # composer
        composer_prompts.append(prompt)
        state["composer"] += 1
        composed = step1_composed if state["composer"] == 1 else step2_composed
        return _run_dict(
            json.dumps(
                {
                    "adopted": True,
                    "contrastive_score_delta": 0.3,
                    "summary": f"step {state['composer']} merged",
                    "evidence": ["errors removed"],
                    "composed_edits": composed,
                }
            )
        )

    result = run_h2_task(
        "stabilize the parser",
        workspace=tmp_path,
        mode="sequential",
        budget_k=2,
        runner_fn=runner,
        experience_dir=tmp_path / "exp",
    )

    assert result["adopted"] is True
    assert result["assay_receipt"]["status"] == "CONTRASTIVE_PASS"
    assert {e["path"] for e in result["composed_edits"]} == {"memory.md", "skills/parser/SKILL.md"}
    assert result["final_output"] == "task-out-7"  # ref + 2 probes + composed, twice

    # step-1 composed edits carried into step-2 prompts...
    assert len(proposer_prompts) == 4
    assert sum("step1 memory" in p for p in proposer_prompts) == 2  # exactly the two step-2 proposals
    assert "step1 memory" in composer_prompts[1]  # and into the step-2 composer view
    assert "step1 memory" not in composer_prompts[0]

    # ...and into step-2 candidate overlays (materialization carry-forward)
    # snapshot order: s1 gen, s1 dom, s1 composed, s2 gen, s2 dom, s2 composed
    # (the first two carry whatever the committed base harness ships, which
    # may itself define memory.md — Worker 1A's config/harness is live)
    assert "step1 memory" not in (task_memory_snapshots[0] or "")
    assert "step1 memory" not in (task_memory_snapshots[1] or "")
    assert task_memory_snapshots[2] == "step1 memory\n"
    assert task_memory_snapshots[3] == "step1 memory\n"
    assert task_memory_snapshots[4] == "step1 memory\n"
    assert task_memory_snapshots[5] == "step1 memory\n"

    # rollouts: reference + 4 probes + 2 composed = 7
    assert result["ledger"]["rollouts"] == 7
    assert result["ledger"]["max_rollouts"] == 12  # default max(6, budget_k*4+4)

    lesson = Path(result["experience_path"]).read_text(encoding="utf-8")
    assert "[CONTRASTIVE_PASS]" in lesson
    assert "memory.md, skills/parser/SKILL.md" in lesson


# ---------------------------------------------------------------------------
# run_h2_task: deterministic verify_cmd earns PASS / FAIL honestly
# ---------------------------------------------------------------------------


def test_run_h2_task_verify_cmd_pass_and_fail(tmp_path: Path) -> None:
    gen_edits = [{"path": "memory.md", "mode": "write", "content": "v2\n"}]

    def make_runner() -> tuple[list[str], object]:
        calls: list[str] = []

        def runner(role, route, prompt, overlay_dir):
            calls.append(role)
            if role == "task":
                n = calls.count("task")
                return _run_dict(f"task-{n}")
            if role == "proposer":
                return _run_dict(json.dumps({"track": "general", "diagnosis": "d", "bottleneck": "b", "edits": gen_edits}))
            return _run_dict(
                json.dumps(
                    {
                        "adopted": True,
                        "contrastive_score_delta": 0.2,
                        "summary": "single-track merge",
                        "evidence": ["verify ok"],
                        "composed_edits": gen_edits,
                    }
                )
            )

        return calls, runner

    calls_a, runner_a = make_runner()
    passed = run_h2_task(
        "verify task",
        workspace=tmp_path,
        mode="parallel",
        budget_k=1,
        verify_cmd=["true"],
        runner_fn=runner_a,
        experience_dir=tmp_path / "exp-a",
    )
    assert passed["assay_receipt"]["status"] == "PASS"
    assert passed["assay_receipt"]["contrastive"] is False
    assert passed["adopted"] is True
    assert passed["ok"] is True
    assert passed["final_verify_ok"] is True
    assert Path(passed["experience_path"]).read_text(encoding="utf-8").count("[PASS]") == 1

    calls_b, runner_b = make_runner()
    failed = run_h2_task(
        "verify task",
        workspace=tmp_path,
        mode="parallel",
        budget_k=1,
        verify_cmd=["false"],
        runner_fn=runner_b,
        experience_dir=tmp_path / "exp-b",
    )
    assert failed["assay_receipt"]["status"] == "FAIL"
    assert failed["assay_receipt"]["contrastive"] is False
    assert failed["adopted"] is False  # composed probe rejected on verify FAIL
    assert failed["ok"] is False
    assert failed["final_verify_ok"] is False
    assert failed["experience_path"] is None  # failures never distill lessons
    assert not (tmp_path / "exp-b").exists()


# ---------------------------------------------------------------------------
# run_h2_task: hard budget caps
# ---------------------------------------------------------------------------


def test_run_h2_task_hard_budget_caps(tmp_path: Path) -> None:
    all_calls: list[str] = []

    def runner(role, route, prompt, overlay_dir):
        all_calls.append(role)
        if role == "task":
            return _run_dict("out")
        if role == "proposer":
            return _run_dict(json.dumps({"track": "general", "edits": [{"path": "memory.md", "mode": "write", "content": "x"}]}))
        return _run_dict(json.dumps({"adopted": True, "summary": "s", "evidence": [], "composed_edits": [{"path": "memory.md", "mode": "write", "content": "y"}]}))

    # rollout cap: max_rollouts=3 stops after reference + the two step-1 probes
    result = run_h2_task(
        "budget task",
        workspace=tmp_path,
        mode="sequential",
        budget_k=3,
        runner_fn=runner,
        max_rollouts=3,
        experience_dir=tmp_path / "exp",
    )
    assert result["ledger"]["rollouts"] == 3
    assert result["ledger"]["budget_exhausted"] is True
    assert all_calls.count("task") == 3
    assert all_calls.count("proposer") == 2
    assert all_calls.count("composer") == 0  # composer skipped once budget died
    assert result["adopted"] is False
    assert result["assay_receipt"]["status"] == "UNMEASURED"
    assert all(p["status"] == "DONE" for p in result["probes"])
    assert result["experience_path"] is None

    # token cap: proposals spend the budget, probes are skipped before dispatch
    all_calls.clear()
    result_tok = run_h2_task(
        "budget task",
        workspace=tmp_path,
        mode="parallel",
        budget_k=1,
        runner_fn=runner,
        max_tokens=400,  # 4 calls x (100 in + 40 out) = 560 > cap
        experience_dir=tmp_path / "exp",
    )
    assert result_tok["ledger"]["tokens_in"] == 300
    assert result_tok["ledger"]["tokens_out"] == 120
    assert all_calls.count("task") == 1  # only the reference rollout
    assert all(p["status"] == "SKIPPED" for p in result_tok["probes"])
    assert result_tok["adopted"] is False
    assert result_tok["assay_receipt"]["status"] == "UNMEASURED"


# ---------------------------------------------------------------------------
# Level 2: experience library
# ---------------------------------------------------------------------------


def test_experience_library_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = tmp_path / "exp"
    monkeypatch.delenv("NEXUS_EXPERIENCE_DIR", raising=False)

    # resolve_experience_dir honors the env var over the default
    monkeypatch.setenv("NEXUS_EXPERIENCE_DIR", str(tmp_path / "env-exp"))
    from nexus.harness2 import resolve_experience_dir

    assert resolve_experience_dir() == tmp_path / "env-exp"
    assert resolve_experience_dir(exp) == exp  # explicit path still wins
    monkeypatch.delenv("NEXUS_EXPERIENCE_DIR", raising=False)

    assert _domain_slug("Python 3!!") == "python-3"
    assert _domain_slug("  ") == "general"
    assert load_domain_experience("Python 3!!", experience_dir=exp) == ""

    # only verified wins are distilled
    assert reflect_and_record_experience("python", task="t", summary="s", edits=[], evidence=[], status="FAIL", experience_dir=exp) is None
    assert reflect_and_record_experience("python", task="t", summary="s", edits=[], evidence=[], status="UNMEASURED", experience_dir=exp) is None

    p1 = reflect_and_record_experience(
        "python",
        task="task one",
        summary="works well",
        edits=[{"path": "memory.md", "mode": "write", "content": "x"}],
        evidence=["errors removed"],
        status="PASS",
        experience_dir=exp,
    )
    assert p1 is not None and p1.exists()
    text1 = p1.read_text(encoding="utf-8")
    assert "## Lesson" in text1 and "[PASS]" in text1
    assert "task one" in text1 and "memory.md" in text1 and "errors removed" in text1

    p2 = reflect_and_record_experience(
        "python", task="task two", summary="s2", edits=[], evidence=["e"], status="CONTRASTIVE_PASS", experience_dir=exp
    )
    assert p2 == p1  # same file, appended atomically

    domains = list_experience_domains(experience_dir=exp)
    assert [d["domain"] for d in domains] == ["python"]
    assert domains[0]["entries"] == 2
    assert domains[0]["bytes"] > 0

    # max_entries pruning trims the OLDEST lessons
    reflect_and_record_experience("python", task="task three", summary="s", edits=[], evidence=[], status="PASS", experience_dir=exp, max_entries=2)
    reflect_and_record_experience("python", task="task four", summary="s", edits=[], evidence=[], status="PASS", experience_dir=exp, max_entries=2)
    text = load_domain_experience("python", experience_dir=exp)
    assert text.count("## Lesson") == 2
    assert "task one" not in text and "task two" not in text
    assert "task three" in text and "task four" in text

    # load caps at max_chars and keeps the most-recent tail
    reflect_and_record_experience(
        "caps", task="long task", summary="y" * 500, edits=[], evidence=[], status="PASS", experience_dir=exp
    )
    capped = load_domain_experience("caps", experience_dir=exp, max_chars=100)
    assert 0 < len(capped) <= 100
    assert len(load_domain_experience("caps", experience_dir=exp, max_chars=0)) == 0
    full = load_domain_experience("caps", experience_dir=exp)
    assert len(full) > 100  # default cap keeps everything for a small file

    # missing experience dir lists nothing
    assert list_experience_domains(tmp_path / "no-such-dir") == []


def test_promote_experience_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = tmp_path / "exp"
    reflect_and_record_experience(
        "python", task="t1", summary="s1", edits=[], evidence=[], status="PASS", experience_dir=exp
    )

    # read-only mode: no writes, but exposes the library facts
    info = promote_experience("python", experience_dir=exp)
    assert info["domain"] == "python"
    assert info["entries"] == 1
    assert info["written"] is False and info["target"] == ""
    assert "[PASS]" in info["excerpt"]

    # project promotion writes <workspace>/.nexus/memory.md atomically
    ws = tmp_path / "project"
    promoted = promote_experience("python", workspace=ws, write_project=True, experience_dir=exp)
    assert promoted["written"] is True
    mem = ws / ".nexus" / "memory.md"
    assert mem.is_file()
    assert "[PASS]" in mem.read_text(encoding="utf-8")

    # a second promotion appends rather than clobbers
    reflect_and_record_experience(
        "python", task="t2", summary="s2", edits=[], evidence=[], status="CONTRASTIVE_PASS", experience_dir=exp
    )
    promote_experience("python", workspace=ws, write_project=True, experience_dir=exp)
    promoted_text = mem.read_text(encoding="utf-8")
    assert promoted_text.count("# Nexus promoted experience: python") == 2

    # protected paths are refused: NEXUS_PROTECTED_PATHS entries
    fake_home = tmp_path / "home"
    (fake_home / ".gemini").mkdir(parents=True)
    protected_root = tmp_path / "protected-area"
    protected_root.mkdir()
    monkeypatch.setenv("NEXUS_PROTECTED_PATHS", os.pathsep.join([str(fake_home), str(protected_root)]))
    refused = promote_experience("python", workspace=fake_home / ".gemini", write_project=True, experience_dir=exp)
    assert refused["written"] is False and "protected" in refused["error"]
    refused2 = promote_experience("python", workspace=protected_root / "sub", write_project=True, experience_dir=exp)
    assert refused2["written"] is False and "protected" in refused2["error"]

    # a workspace without write_project never writes
    untouched = tmp_path / "untouched"
    promote_experience("python", workspace=untouched, write_project=False, experience_dir=exp)
    assert not untouched.exists()

    # an unrecorded domain reports an honest error
    missing = promote_experience("never-recorded", workspace=tmp_path, write_project=True, experience_dir=exp)
    assert missing["written"] is False and missing["error"]


# ---------------------------------------------------------------------------
# Renderers: exact-width discipline
# ---------------------------------------------------------------------------


def test_renderers_width_discipline(tmp_path: Path) -> None:
    synthetic = {
        "task": "very long task name " * 12,
        "domain": "python",
        "mode": "parallel",
        "budget_k": 1,
        "dry_run": False,
        "adopted": True,
        "final_output": "output\nwith newline and \x1b[31mANSI colors\x1b[0m inside " * 4,
        "composed_edits": [{"path": "memory.md", "mode": "write", "content": "x"}],
        "contrastive_summary": "summary " * 40,
        "evidence": ["ev " * 80, "second ev", "third ev"],
        "reference": {"status": "DONE"},
        "probes": [{}, {}, {}],
        "composed_probe": None,
        "final_verify_ok": None,
        "assay_receipt": {
            "schema": "nexus-assay/v1",
            "status": "CONTRASTIVE_PASS",
            "subject_sha256": "a" * 64,
        },
        "ledger": {"rollouts": 4, "max_rollouts": 8, "tokens_in": 700, "tokens_out": 280, "max_tokens": 120000},
        "experience_path": None,
    }
    for width in (56, 80, 88, 120):
        panel = render_h2_summary(synthetic, width=width)
        for line in panel.splitlines():
            assert visible_len(line) <= width, f"width {width} exceeded: {line!r}"
        assert "CONTRASTIVE_PASS" in panel

    exp_panel = render_experience_summary(
        [{"domain": "python", "entries": 3, "bytes": 900, "path": "/x/EXPERIENCE.md"}],
        domain_text="## Lesson t [PASS]\n- **Task:** very long task line " * 3,
        domain="python",
        width=80,
    )
    for line in exp_panel.splitlines():
        assert visible_len(line) <= 80
    assert "python: 3 lessons" in exp_panel

    empty_panel = render_experience_summary([], width=80)
    for line in empty_panel.splitlines():
        assert visible_len(line) <= 80
    assert "no experience recorded yet" in empty_panel

    # a real mocked run also renders within 80 cols
    def runner(role, route, prompt, overlay_dir):
        if role == "task":
            return _run_dict("ok")
        if role == "proposer":
            return _run_dict(json.dumps({"track": "general", "edits": [{"path": "memory.md", "mode": "write", "content": "x"}]}))
        return _run_dict(json.dumps({"adopted": True, "summary": "s", "evidence": ["e"], "composed_edits": [{"path": "memory.md", "mode": "write", "content": "x"}]}))

    real = run_h2_task(
        "render me",
        workspace=tmp_path,
        mode="parallel",
        budget_k=1,
        runner_fn=runner,
        experience_dir=tmp_path / "exp",
        record_experience=False,
    )
    for line in render_h2_summary(real, width=80).splitlines():
        assert visible_len(line) <= 80


def test_call_role_isolates_proposer_and_composer_from_workspace(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    class _FakeRes:
        output = '{"edits": []}'
        status = "DONE"
        tokens_in = 10
        tokens_out = 5
        elapsed_ms = 12
        tool_calls = 0
        thinking = ""
        error = ""

    def fake_execute_route(
        trace_id: str,
        route_key: str,
        route_cfg: dict,
        prompt: str,
        *,
        workdir: Path | None = None,
        agent_mode: str = "build",
        harness_overlay: Path | None = None,
        use_harness_context: bool = False,
    ) -> _FakeRes:
        captured.append(
            {
                "route": route_key,
                "tools": route_cfg.get("tools"),
                "prompt": prompt,
                "workdir": workdir,
                "workdir_exists_during_call": bool(workdir and workdir.is_dir()),
                "agent_mode": agent_mode,
                "use_harness_context": use_harness_context,
            }
        )
        return _FakeRes()

    import nexus.backends as _backends
    import nexus.harness2 as _harness2
    import nexus.router as _router

    monkeypatch.setattr(_backends, "execute_route", fake_execute_route)
    monkeypatch.setattr(
        _router,
        "load_routes",
        lambda: {"routes": {"triage": {"backend": "opencode", "model": "m", "tools": True}}},
    )

    for role in ("proposer", "composer"):
        out = _harness2._call_role(None, role, "triage", '{"ask": 1}', None)
        assert out["status"] == "DONE"

    assert len(captured) == 2
    for call in captured:
        assert call["tools"] is False
        assert call["agent_mode"] == "plan"
        assert call["use_harness_context"] is False
        assert call["workdir"] is not None
        assert call["workdir_exists_during_call"] is True
        assert not call["workdir"].exists(), "temp scratch dir must be cleaned up after meta call"
        assert "Do NOT invoke any tools" in call["prompt"]


def test_call_role_forwards_workspace_for_task_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict] = []

    class _FakeRes:
        output = "ok"
        status = "DONE"
        tokens_in = 5
        tokens_out = 3
        elapsed_ms = 7
        tool_calls = 0
        thinking = ""
        error = ""

    def fake_execute_route(
        trace_id: str,
        route_key: str,
        route_cfg: dict,
        prompt: str,
        *,
        workdir: Path | None = None,
        harness_overlay: Path | None = None,
        use_harness_context: bool = False,
    ) -> _FakeRes:
        seen.append({"cfg_workdir": route_cfg.get("workdir"), "workdir": workdir})
        return _FakeRes()

    import nexus.backends as _backends
    import nexus.harness2 as _harness2
    import nexus.router as _router

    monkeypatch.setattr(_backends, "execute_route", fake_execute_route)
    monkeypatch.setattr(
        _router,
        "load_routes",
        lambda: {"routes": {"code": {"backend": "opencode", "model": "m"}}},
    )

    out = _harness2._call_role(None, "task", "code", "do work", None, workspace=tmp_path)
    assert out["status"] == "DONE"
    assert seen == [{"cfg_workdir": str(tmp_path), "workdir": tmp_path}]


