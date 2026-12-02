"""Tests for Harness² integration in the CRSI outer loop (nexus/evolve.py).

Covers the `harness` scope preset and policy file, dual-track Proposer prompts,
domain EXPERIENCE.md injection, the Composer synthesis path, and the
parallel/sequential loop modes. Zero network calls: every optimizer
interaction uses an ``optimizer_fn`` mock.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import nexus.evolve as evolve_mod
from nexus import sim
from nexus.evolve import (
    IMMUTABLE_LOCKED_FILES,
    BenchmarkSpec,
    EvalReport,
    ScopePolicy,
    build_composer_prompt,
    build_proposer_prompt,
    run_evolve_loop,
    run_evolve_round,
)

HARNESS_POLICY_PATH = PROJECT_ROOT / "config" / "policies" / "harness.json"


# --------------------------------------------------------------------------- fixtures


def _routes(*, alpha_broken: bool, beta_broken: bool, code_broken: bool = False) -> dict:
    return {
        "default_route": "fallback",
        "routes": {
            "alpha": {
                "backend": "opencode",
                "model": "opencode/alpha-free",
                "quota_tier": "FREE",
                "keywords": [] if alpha_broken else ["alpha"],
            },
            "beta": {
                "backend": "opencode",
                "model": "opencode/beta-free",
                "quota_tier": "FREE",
                "keywords": [] if beta_broken else ["beta"],
            },
            "code": {
                "backend": "opencode",
                "model": "opencode/code-free",
                "quota_tier": "FREE",
                "keywords": [] if code_broken else ["code"],
            },
            "fallback": {
                "backend": "opencode",
                "model": "opencode/fallback-free",
                "quota_tier": "FREE",
                "keywords": ["fallback"],
            },
        },
        "precedence": ["alpha", "beta", "code", "fallback"],
    }


def _write_routes(workspace: Path, data: dict) -> None:
    config = workspace / "config"
    config.mkdir(parents=True, exist_ok=True)
    (config / "routes.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def _spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name="mini-h2",
        domain="routing",
        editable_files=["config/routes.json"],
        locked_files=[],
        evolve_tasks=[
            {"id": "t1", "prompt": "alpha request", "expected_route": "alpha"},
            {"id": "t2", "prompt": "beta request", "expected_route": "beta"},
            {"id": "t3", "prompt": "code change", "expected_route": "code"},
        ],
        held_out_tasks=[
            {"id": "h1", "prompt": "zeta heldout probe", "expected_route": "beta"},
        ],
    )


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    _write_routes(tmp_path, _routes(alpha_broken=True, beta_broken=True))
    return tmp_path


def _proposal(routes_data: dict, *, predicted: list[str], what: str) -> str:
    return json.dumps(
        {
            "problem_id": "new",
            "problem_name": what,
            "tier": "adaptable",
            "action": "revise",
            "what": what,
            "predicted": predicted,
            "edits": [
                {
                    "path": "config/routes.json",
                    "mode": "write",
                    "content": json.dumps(routes_data),
                }
            ],
        }
    )


def _all_attempts(ledger: dict) -> list[dict]:
    return [
        attempt
        for problem in ledger.get("problems") or []
        for attempt in problem.get("attempts") or []
    ]


# --------------------------------------------------------------------------- scope policy


def test_harness_scope_preset_allows_and_locks() -> None:
    policy = ScopePolicy.for_scope("harness")
    assert "config/routes.json" in policy.editable_files
    assert set(policy.editable_dirs) == {"config/harness", "config/profiles"}

    for allowed in (
        "config/harness/guardrails.md",
        "config/harness/skills/x/SKILL.md",
        "config/profiles/custom.json",
        "config/routes.json",
    ):
        ok, errors = policy.validate_paths([allowed], Path("/tmp/h2-ws"))
        assert ok, (allowed, errors)

    for locked in (
        "config/harness/hooks.json",
        "nexus/harness.py",
        "nexus/harness2.py",
        "nexus/tools.py",
        *IMMUTABLE_LOCKED_FILES,
    ):
        ok, _errors = policy.validate_paths([locked], Path("/tmp/h2-ws"))
        assert not ok, f"{locked} must stay locked under the harness scope"


def test_harness_policy_file_matches_preset() -> None:
    preset = ScopePolicy.for_scope("harness")
    loaded = ScopePolicy.load(HARNESS_POLICY_PATH)
    assert loaded.editable_files == preset.editable_files
    assert loaded.editable_dirs == preset.editable_dirs
    assert loaded.locked_files == preset.locked_files
    assert loaded.max_file_bytes == preset.max_file_bytes == 524288

    raw = json.loads(HARNESS_POLICY_PATH.read_text(encoding="utf-8"))
    assert raw["editable_files"] == ["config/routes.json"]
    assert raw["editable_dirs"] == ["config/harness", "config/profiles"]
    assert "config/harness/hooks.json" in raw["locked_files"]
    assert set(IMMUTABLE_LOCKED_FILES) <= set(raw["locked_files"])


def test_harness_modules_are_immutable() -> None:
    for required in (
        "nexus/harness.py",
        "nexus/harness2.py",
        "nexus/tools.py",
        "config/harness/hooks.json",
    ):
        assert required in IMMUTABLE_LOCKED_FILES


# --------------------------------------------------------------------------- proposer prompt


def _evolve_baseline() -> EvalReport:
    return EvalReport(
        split="evolve",
        results={"t1": False, "t2": True},
        traces={"t1": "expected alpha, got beta"},
        passed=1,
        total=2,
        score=0.5,
        policy_models=["default"],
    )


def _ledger() -> dict:
    return sim.new_ledger(domain="routing", benchmark="mini-h2")


def test_proposer_prompt_dual_track_sections() -> None:
    ledger = _ledger()
    general = build_proposer_prompt(
        ledger,
        _evolve_baseline(),
        {"config/routes.json": "{}"},
        round_num=2,
        domain="routing",
        policy_models=["default"],
        track="general",
    )
    assert "## Proposer Track: General Agentic Editor" in general
    assert "## Proposer Track: Domain-Specific Editor" not in general

    domain = build_proposer_prompt(
        ledger,
        _evolve_baseline(),
        {"config/routes.json": "{}"},
        round_num=2,
        domain="routing",
        policy_models=["default"],
        track="domain",
    )
    assert "## Proposer Track: Domain-Specific Editor" in domain
    assert "## Proposer Track: General Agentic Editor" not in domain

    # Backward compatibility: the default prompt carries neither track section.
    unified = build_proposer_prompt(
        ledger,
        _evolve_baseline(),
        {"config/routes.json": "{}"},
        round_num=2,
        domain="routing",
        policy_models=["default"],
    )
    assert "## Proposer Track:" not in unified


def test_proposer_prompt_injects_experience_before_ledger() -> None:
    prompt = build_proposer_prompt(
        _ledger(),
        _evolve_baseline(),
        {"config/routes.json": "{}"},
        round_num=1,
        domain="routing",
        policy_models=["default"],
        experience_md="LESSON: restore alpha keywords before beta.",
    )
    assert "## Distilled Domain Experience (EXPERIENCE.md)" in prompt
    assert "LESSON: restore alpha keywords before beta." in prompt
    assert prompt.index("Distilled Domain Experience") < prompt.index(
        "## Complete SIM LEDGER"
    )

    without = build_proposer_prompt(
        _ledger(),
        _evolve_baseline(),
        {"config/routes.json": "{}"},
        round_num=1,
        domain="routing",
        policy_models=["default"],
    )
    assert "Distilled Domain Experience" not in without


# --------------------------------------------------------------------------- composer prompt


def _candidate(sample: str, track: str, predicted: list[str]) -> dict:
    return {
        "sample": sample,
        "track": track,
        "what": f"fix {predicted}",
        "fixed": list(predicted),
        "score": 0.66,
        "latency_ms": 12.0,
        "edits": [{"path": "config/routes.json", "mode": "write", "content": "{}"}],
        "scope_ok": True,
        "error": "",
        "regressed": [],
    }


def test_composer_prompt_firewall_rejects_held_out_split() -> None:
    held = EvalReport(
        split="held_out",
        results={"h1": True},
        traces={},
        passed=1,
        total=1,
        score=1.0,
        policy_models=["default"],
    )
    with pytest.raises(ValueError, match="held-out firewall"):
        build_composer_prompt(
            _ledger(),
            held,
            [_candidate("r1s1", "general", ["t1"])],
            {"config/routes.json": "{}"},
            round_num=1,
            domain="routing",
            policy_models=["default"],
        )


def test_composer_prompt_contents() -> None:
    prompt = build_composer_prompt(
        _ledger(),
        _evolve_baseline(),
        [
            _candidate("r1s1", "general", ["t1"]),
            _candidate("r1s2", "domain", ["t2"]),
        ],
        {"config/routes.json": '{"default_route": "alpha"}'},
        round_num=4,
        domain="routing",
        policy_models=["default"],
    )
    for fragment in (
        "You are the Composer",
        "r1s1",
        "r1s2",
        '"track": "general"',
        '"track": "domain"',
        "fixed",
        "latency_ms",
        '"edits"',
        '"problem_id"',
        "config/routes.json",
        '{"default_route": "alpha"}',
        "ONE composite proposal",
    ):
        assert fragment in prompt, fragment


# --------------------------------------------------------------------------- round: dual track + composer


def test_round_dual_track_and_composer_merges_disjoint_fixes(
    workspace: Path, tmp_path: Path
) -> None:
    spec = _spec()
    ledger = _sim_ledger()
    fixed_alpha = _routes(alpha_broken=False, beta_broken=True)
    fixed_beta = _routes(alpha_broken=True, beta_broken=False)
    fixed_both = _routes(alpha_broken=False, beta_broken=False)

    def optimizer(role: str, prompt: str) -> str:
        if role == "proposer":
            if "Proposer Track: General Agentic Editor" in prompt:
                return _proposal(fixed_alpha, predicted=["t1"], what="fix alpha keywords")
            assert "Proposer Track: Domain-Specific Editor" in prompt
            return _proposal(fixed_beta, predicted=["t2"], what="fix beta keywords")
        if role == "composer":
            assert "You are the Composer" in prompt
            return _proposal(fixed_both, predicted=["t1", "t2"], what="merge alpha and beta")
        assert role == "selector"
        return json.dumps({"selected_sample": "composed", "rationale": "composite wins"})

    summary = run_evolve_round(
        workspace,
        spec,
        ledger,
        round_num=1,
        candidates_k=2,
        compose_candidates=True,
        optimizer_fn=optimizer,
        events_path=tmp_path / "events.jsonl",
    )

    by_sample = {cand["sample"]: cand for cand in summary["candidates"]}
    assert by_sample["r1s1"]["track"] == "general"
    assert by_sample["r1s2"]["track"] == "domain"
    assert by_sample["composed"]["track"] == "composed"
    assert by_sample["composed"]["sample"] == "composed"
    assert by_sample["composed"]["score"] == 1.0
    assert by_sample["composed"]["fixed"] == ["t1", "t2"]
    assert by_sample["r1s1"]["score"] < by_sample["composed"]["score"]
    assert by_sample["r1s2"]["score"] < by_sample["composed"]["score"]

    assert summary["winner"] == "composed"
    assert summary["promoted"] is True
    accepted = [a for a in _all_attempts(ledger) if a["accepted"]]
    assert [a["sample"] for a in accepted] == ["composed"]
    assert sim.validate_sim(ledger)[0]


def _sim_ledger() -> dict:
    return sim.new_ledger(domain="routing", benchmark="mini-h2")


def test_round_composer_locked_file_rejected_cleanly(
    workspace: Path, tmp_path: Path
) -> None:
    spec = _spec()
    ledger = _sim_ledger()
    fixed_alpha = _routes(alpha_broken=False, beta_broken=True)
    fixed_beta = _routes(alpha_broken=True, beta_broken=False)

    def optimizer(role: str, prompt: str) -> str:
        if role == "proposer":
            data = fixed_alpha if "General Agentic Editor" in prompt else fixed_beta
            return _proposal(data, predicted=["t1"], what="partial fix")
        if role == "composer":
            return json.dumps(
                {
                    "problem_id": "new",
                    "problem_name": "tamper hooks",
                    "tier": "adaptable",
                    "action": "new",
                    "what": "attempt to edit locked hooks",
                    "predicted": [],
                    "edits": [
                        {
                            "path": "config/harness/hooks.json",
                            "mode": "write",
                            "content": "{}",
                        }
                    ],
                }
            )
        return json.dumps({"selected_sample": "r1s1", "rationale": "fallback"})

    summary = run_evolve_round(
        workspace,
        spec,
        ledger,
        round_num=1,
        candidates_k=2,
        compose_candidates=True,
        optimizer_fn=optimizer,
        policy=ScopePolicy.for_scope("harness"),
        events_path=tmp_path / "events.jsonl",
    )

    composed = next(c for c in summary["candidates"] if c["sample"] == "composed")
    assert composed["scope_ok"] is False
    assert "PermissionError" in composed["error"]
    assert composed["accepted"] is False
    assert summary["winner"] in {"r1s1", "r1s2"}
    assert not (workspace / "config" / "harness" / "hooks.json").exists()
    attempts = {a["sample"]: a for a in _all_attempts(ledger)}
    assert attempts["composed"]["accepted"] is False
    assert sim.validate_sim(ledger)[0]


def test_round_composer_regression_rejected_cleanly(
    workspace: Path, tmp_path: Path
) -> None:
    spec = _spec()
    ledger = _sim_ledger()
    fixed_alpha = _routes(alpha_broken=False, beta_broken=True)
    fixed_beta = _routes(alpha_broken=True, beta_broken=False)
    # Merge both fixes but drop the code keywords: t3 regresses.
    regressing = _routes(alpha_broken=False, beta_broken=False, code_broken=True)

    def optimizer(role: str, prompt: str) -> str:
        if role == "proposer":
            data = fixed_alpha if "General Agentic Editor" in prompt else fixed_beta
            return _proposal(data, predicted=["t1"], what="partial fix")
        if role == "composer":
            return _proposal(regressing, predicted=["t1", "t2"], what="bad merge")
        return json.dumps({"selected_sample": "composed", "rationale": "tempting"})

    summary = run_evolve_round(
        workspace,
        spec,
        ledger,
        round_num=1,
        candidates_k=2,
        compose_candidates=True,
        optimizer_fn=optimizer,
        events_path=tmp_path / "events.jsonl",
    )

    composed = next(c for c in summary["candidates"] if c["sample"] == "composed")
    assert composed["regressed"] == ["t3"]
    assert composed["accepted"] is False
    assert summary["winner"] in {"r1s1", "r1s2"}
    assert summary["promoted"] is True
    attempts = {a["sample"]: a for a in _all_attempts(ledger)}
    assert attempts["composed"]["regressed"] == ["t3"]
    assert sim.validate_sim(ledger)[0]


def test_round_promotion_records_experience(
    workspace: Path, tmp_path: Path
) -> None:
    spec = _spec()
    ledger = _sim_ledger()
    fixed_alpha = _routes(alpha_broken=False, beta_broken=False)
    experience_dir = tmp_path / "experience"

    summary = run_evolve_round(
        workspace,
        spec,
        ledger,
        round_num=1,
        candidates_k=1,
        apply_changes=True,
        optimizer_fn=lambda role, prompt: _proposal(
            fixed_alpha, predicted=["t1", "t2"], what="restore alpha and beta keywords"
        ),
        experience_dir=experience_dir,
        events_path=tmp_path / "events.jsonl",
    )

    assert summary["promoted"] is True
    assert summary["applied"] is True
    lesson = experience_dir / "routing" / "EXPERIENCE.md"
    assert lesson.is_file()
    text = lesson.read_text(encoding="utf-8")
    assert "PASS" in text
    assert "evolve:mini-h2:r1" in text
    assert "restore alpha and beta keywords" in text
    applied = json.loads((workspace / "config" / "routes.json").read_text(encoding="utf-8"))
    assert applied["routes"]["alpha"]["keywords"] == ["alpha"]
    assert applied["routes"]["beta"]["keywords"] == ["beta"]


# --------------------------------------------------------------------------- loop modes


def test_loop_sequential_and_parallel_dry_run(
    workspace: Path, tmp_path: Path
) -> None:
    spec = _spec()
    for mode in ("sequential", "parallel"):
        loop = run_evolve_loop(
            workspace,
            spec,
            rounds=1,
            candidates_k=2,
            dry_run=True,
            mode=mode,
            events_path=tmp_path / f"events-{mode}.jsonl",
        )
        assert loop["mode"] == mode
        assert loop["rounds_run"] == 1
        assert len(loop["rounds"][0]["candidates"]) == 2


def test_loop_mode_controls_parallel_candidates(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _spec()
    captured: list[bool] = []

    def fake_round(*args, **kwargs) -> dict:
        captured.append(kwargs.get("parallel_candidates"))
        return {
            "round": kwargs.get("round_num", 1),
            "promoted": False,
            "applied": False,
            "candidates": [],
        }

    monkeypatch.setattr(evolve_mod, "run_evolve_round", fake_round)

    run_evolve_loop(workspace, spec, rounds=1, candidates_k=2, mode="parallel")
    run_evolve_loop(workspace, spec, rounds=1, candidates_k=2, mode="sequential")
    run_evolve_loop(
        workspace, spec, rounds=1, candidates_k=2, mode="parallel", parallel_candidates=False
    )
    run_evolve_loop(
        workspace, spec, rounds=1, candidates_k=1, mode="parallel"
    )

    assert captured == [True, False, False, False]


def test_loop_rejects_unknown_mode(workspace: Path) -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        run_evolve_loop(workspace, _spec(), rounds=1, dry_run=True, mode="turbo")
