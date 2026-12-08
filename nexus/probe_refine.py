"""Probe-and-Refine repository guidance tuner (`arXiv:2606.20512`).

Audits AGENTS.md/CLAUDE.md/GEMINI.md files to distinguish high-signal procedural
guardrails and non-inferable commands from bloated static repository tours, runs
synthetic probe checks, and stages minimal subtraction-first diffs.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

STATIC_TOUR_HEADING_RE = re.compile(
    r"\b(directory|folder|file\s+structure|module\s+map|architecture\s+overview|tree|walkthrough)\b",
    re.IGNORECASE,
)
PROCEDURAL_LINE_RE = re.compile(
    r"(`[^`]+`|\b(never|always|must|avoid|use|run|exit|port|timeout|env|lock|guard|test|pytest)\b)",
    re.IGNORECASE,
)


def parse_sections(text: str) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    cur_title = "(preamble)"
    cur_lines: list[str] = []
    in_fence = False
    for ln in text.splitlines():
        stripped = ln.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            cur_lines.append(ln)
            continue
        if not in_fence and (ln.startswith("## ") or ln.startswith("# ")):
            if cur_lines or cur_title != "(preamble)":
                sections.append({"title": cur_title, "lines": cur_lines})
            cur_title = ln.strip()
            cur_lines = []
        else:
            cur_lines.append(ln)
    if cur_lines or cur_title != "(preamble)":
        sections.append({"title": cur_title, "lines": cur_lines})
    return sections


def audit_guidance(text: str) -> dict[str, Any]:
    """Score guidance density and flag bloated static repo-tour sections."""
    sections = parse_sections(text)
    total_bytes = len(text.encode("utf-8"))
    bloated_sections: list[str] = []
    procedural_lines = 0
    total_nonempty = 0

    for sec in sections:
        body = "\n".join(sec["lines"])
        sec_bytes = len(body.encode("utf-8"))
        if STATIC_TOUR_HEADING_RE.search(sec["title"]) and sec_bytes > 1200:
            bloated_sections.append(sec["title"])
        for ln in sec["lines"]:
            s = ln.strip()
            if not s:
                continue
            total_nonempty += 1
            if PROCEDURAL_LINE_RE.search(s):
                procedural_lines += 1

    signal_ratio = (procedural_lines / total_nonempty) if total_nonempty else 1.0
    return {
        "bytes": total_bytes,
        "sections": len(sections),
        "bloated_sections": bloated_sections,
        "procedural_lines": procedural_lines,
        "total_lines": total_nonempty,
        "signal_ratio": round(signal_ratio, 3),
        "needs_pruning": bool(bloated_sections or total_bytes > 12000),
    }


def build_default_probes(repo_dir: Path) -> list[dict[str, str]]:
    """Generate synthetic bug-fix / command-discovery probes for a repo."""
    probes = [
        {"id": "probe-test-cmd", "question": "How do I run the test suite?", "expect": "pytest"},
        {"id": "probe-security", "question": "Which files or paths are locked?", "expect": "locked"},
        {"id": "probe-streams", "question": "What goes to stdout vs stderr?", "expect": "stdout"},
    ]
    if (repo_dir / "pyproject.toml").is_file():
        probes.append({"id": "probe-pkg", "question": "How is the package configured?", "expect": "pyproject"})
    return probes


def score_probes(guidance_text: str, probes: list[dict[str, str]]) -> float:
    low = guidance_text.lower()
    if not probes:
        return 1.0
    hits = sum(1 for p in probes if p["expect"].lower() in low)
    return hits / len(probes)


def run_probe_refine(
    guidance_path: Path,
    *,
    repo_dir: Optional[Path] = None,
    probes: Optional[list[dict[str, str]]] = None,
    scorer_fn: Optional[Callable[[str, list[dict[str, str]]], float]] = None,
) -> dict[str, Any]:
    """Run subtraction-first Probe-and-Refine on a guidance markdown file."""
    if not guidance_path.is_file():
        return {"status": "error", "reason": f"file not found: {guidance_path}"}

    orig_text = guidance_path.read_text(encoding="utf-8")
    rdir = repo_dir or guidance_path.parent
    probe_set = probes if probes is not None else build_default_probes(rdir)
    scorer = scorer_fn or score_probes

    audit_before = audit_guidance(orig_text)
    baseline_score = scorer(orig_text, probe_set)

    # Prune bloated static tour sections while preserving procedural lines
    sections = parse_sections(orig_text)
    kept_blocks: list[str] = []
    removed_sections: list[str] = []
    for sec in sections:
        if sec["title"] in audit_before["bloated_sections"]:
            proc = [ln for ln in sec["lines"] if PROCEDURAL_LINE_RE.search(ln.strip())]
            if proc:
                kept_blocks.append(sec["title"] + "\n" + "\n".join(proc[:12]))
            removed_sections.append(sec["title"])
        else:
            if sec["title"] == "(preamble)":
                kept_blocks.append("\n".join(sec["lines"]))
            else:
                kept_blocks.append(sec["title"] + "\n" + "\n".join(sec["lines"]))

    refined_text = "\n\n".join(b.strip() for b in kept_blocks if b.strip()).strip() + "\n"
    refined_score = scorer(refined_text, probe_set)

    accepted = refined_score >= baseline_score and len(refined_text) <= len(orig_text)
    diff = "".join(
        difflib.unified_diff(
            orig_text.splitlines(keepends=True),
            refined_text.splitlines(keepends=True),
            fromfile=f"a/{guidance_path.name}",
            tofile=f"b/{guidance_path.name}",
        )
    )
    return {
        "status": "refined" if (accepted and refined_text != orig_text) else "unchanged",
        "path": str(guidance_path),
        "bytes_before": len(orig_text.encode("utf-8")),
        "bytes_after": len(refined_text.encode("utf-8")) if accepted else len(orig_text.encode("utf-8")),
        "baseline_score": round(baseline_score, 3),
        "refined_score": round(refined_score, 3),
        "removed_or_trimmed_sections": removed_sections,
        "diff": diff if accepted else "",
        "refined_text": refined_text if accepted else orig_text,
    }
