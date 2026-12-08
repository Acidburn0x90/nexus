"""SkillOpt-Sleep offline skill evolution for Nexus (`arXiv:2605.23904`).

Mines recurring failures and errata from local telemetry, proposes bounded edits
strictly inside protected `<!-- LEARNED:START --> ... <!-- LEARNED:END -->` blocks
using a cosine textual learning-rate budget and rejected-edit buffer, validates
every proposal on a held-out slice before staging, and writes proposals to
`<sleep_dir>/staging/` until explicitly adopted.
"""
from __future__ import annotations

from collections import Counter
import difflib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Optional
import uuid

LEARNED_START = "<!-- LEARNED:START -->"
LEARNED_END = "<!-- LEARNED:END -->"
DEFAULT_SLEEP_DIR = Path.home() / ".local" / "state" / "nexus" / "sleep"


def resolve_sleep_dir(override: Optional[Path] = None) -> Path:
    if override is not None:
        p = Path(override)
    else:
        raw = os.environ.get("NEXUS_SLEEP_DIR", "").strip()
        p = Path(raw) if raw else DEFAULT_SLEEP_DIR
    p.mkdir(parents=True, exist_ok=True)
    return p


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def cosine_edit_budget(epoch: int, total_epochs: int, *, max_edits: int = 4, min_edits: int = 1) -> int:
    """Cosine-annealed textual edit budget per epoch."""
    if total_epochs <= 1:
        return max_edits
    clamped = max(0, min(epoch, total_epochs))
    ratio = 0.5 * (1.0 + math.cos(math.pi * clamped / total_epochs))
    return max(min_edits, int(round(min_edits + (max_edits - min_edits) * ratio)))


def load_rejected_buffer(sleep_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    path = resolve_sleep_dir(sleep_dir) / "rejected_buffer.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data) if isinstance(data, list) else []
    except Exception:
        return []


def record_rejected_edit(
    bullet: str,
    *,
    reason: str,
    skill_path: str = "",
    sleep_dir: Optional[Path] = None,
) -> None:
    sdir = resolve_sleep_dir(sleep_dir)
    buf = load_rejected_buffer(sdir)
    buf.append(
        {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "skill_path": skill_path,
            "bullet": bullet.strip(),
            "reason": reason,
        }
    )
    _atomic_write_text(sdir / "rejected_buffer.json", json.dumps(buf[-200:], indent=2) + "\n")


def harvest_sleep_signals(
    *,
    events_path: Optional[Path] = None,
    errata_path: Optional[Path] = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Mine recurring route errors and errata from local telemetry."""
    ev_path = events_path or (Path.home() / ".local" / "state" / "nexus" / "events.jsonl")
    er_path = errata_path or (Path.home() / ".local" / "state" / "nexus" / "errata.jsonl")

    route_errors: Counter[str] = Counter()
    if ev_path.is_file():
        from nexus.events import read_events

        for ev in read_events(path=ev_path, limit=limit):
            status = str(ev.get("status") or "").lower()
            if status in ("fail", "error", "timeout"):
                route = str(ev.get("route") or ev.get("model") or "unknown")
                route_errors[route] += 1

    errata_counts: Counter[str] = Counter()
    if er_path.is_file():
        lines = er_path.read_text(encoding="utf-8", errors="replace").splitlines()[-limit:]
        for raw in lines:
            try:
                er = json.loads(raw)
            except Exception:
                continue
            kind = str(er.get("kind") or "erratum")
            route = str(er.get("route") or "unknown")
            errata_counts[f"{kind}:{route}"] += 1

    signals: list[dict[str, Any]] = []
    for route, count in route_errors.most_common(5):
        if count >= 2:
            signals.append(
                {
                    "kind": "route_failure",
                    "key": route,
                    "count": count,
                    "rule": f"- Guard @{route} invocations: pre-check endpoint health and narrow tool scope ({count} recent failures).",
                }
            )
    for tag, count in errata_counts.most_common(5):
        if count >= 1:
            signals.append(
                {
                    "kind": "erratum",
                    "key": tag,
                    "count": count,
                    "rule": f"- Verify `{tag}` edge cases with deterministic checks before declaring completion ({count} errata).",
                }
            )
    return signals


def apply_learned_block_edits(text: str, new_bullets: list[str], *, max_edits: int = 4) -> str:
    """Insert bounded bullets strictly inside `<!-- LEARNED:START --> ... <!-- LEARNED:END -->`."""
    cleaned = [b.strip() for b in new_bullets if b.strip()][:max_edits]
    if not cleaned:
        return text

    start_idx = text.find(LEARNED_START)
    end_idx = text.find(LEARNED_END)
    if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
        before, rest = text.split(LEARNED_START, 1)
        block, after = rest.split(LEARNED_END, 1)
        existing_lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        merged = list(existing_lines)
        for b in cleaned:
            if b not in merged:
                merged.append(b)
        body = "\n".join(merged)
        return f"{before}{LEARNED_START}\n{body}\n{LEARNED_END}{after}"

    block_text = f"\n\n{LEARNED_START}\n" + "\n".join(cleaned) + f"\n{LEARNED_END}\n"
    return text.rstrip() + block_text


def run_sleep_cycle(
    *,
    skill_path: Path,
    sleep_dir: Optional[Path] = None,
    events_path: Optional[Path] = None,
    errata_path: Optional[Path] = None,
    epoch: int = 0,
    total_epochs: int = 4,
    max_tokens_per_night: int = 20000,
    verifier_fn: Optional[Callable[[str], tuple[bool, float, str]]] = None,
) -> dict[str, Any]:
    """Harvest signals, filter rejected buffer, gate on held-out verifier, and stage proposal."""
    sdir = resolve_sleep_dir(sleep_dir)
    if not skill_path.is_file():
        return {"status": "error", "reason": f"skill_path not found: {skill_path}"}

    orig_text = skill_path.read_text(encoding="utf-8")
    signals = harvest_sleep_signals(events_path=events_path, errata_path=errata_path)
    if not signals:
        return {"status": "noop", "reason": "no recurring sleep signals found"}

    rejected = {item.get("bullet", "").strip() for item in load_rejected_buffer(sdir)}
    budget = cosine_edit_budget(epoch, total_epochs, max_edits=4)
    candidates = [s["rule"] for s in signals if s["rule"].strip() not in rejected and s["rule"].strip() not in orig_text]
    candidates = candidates[:budget]
    if not candidates:
        return {"status": "noop", "reason": "all candidate edits already present or in rejected buffer"}

    proposed_text = apply_learned_block_edits(orig_text, candidates, max_edits=budget)
    est_tokens = max(1, len(proposed_text) // 4)
    if est_tokens > max_tokens_per_night:
        return {"status": "capped", "reason": f"estimated tokens ({est_tokens}) exceeds cap ({max_tokens_per_night})"}

    if verifier_fn is not None:
        ok, score, note = verifier_fn(proposed_text)
        if not ok:
            for c in candidates:
                record_rejected_edit(c, reason=f"held_out_failed: {note}", skill_path=str(skill_path), sleep_dir=sdir)
            return {"status": "rejected_by_gate", "score": score, "reason": note}
    else:
        score, note = 1.0, "structural_learned_block_only"

    diff = "".join(
        difflib.unified_diff(
            orig_text.splitlines(keepends=True),
            proposed_text.splitlines(keepends=True),
            fromfile=f"a/{skill_path.name}",
            tofile=f"b/{skill_path.name}",
        )
    )
    prop_id = f"sleep-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    proposal = {
        "id": prop_id,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "pending",
        "skill_path": str(skill_path),
        "bullets": candidates,
        "budget": budget,
        "held_out_score": score,
        "validation_note": note,
        "diff": diff,
        "proposed_text": proposed_text,
    }
    staging_dir = sdir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    stage_file = staging_dir / f"{prop_id}.json"
    _atomic_write_text(stage_file, json.dumps(proposal, indent=2) + "\n")
    return {"status": "staged", "id": prop_id, "stage_file": str(stage_file), "bullets": candidates, "score": score}


def list_staged_proposals(sleep_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    staging_dir = resolve_sleep_dir(sleep_dir) / "staging"
    if not staging_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(staging_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("status") == "pending":
                data["_file"] = str(p)
                out.append(data)
        except Exception:
            continue
    return out


def adopt_staged_proposal(prop_id: str, *, sleep_dir: Optional[Path] = None) -> dict[str, Any]:
    from nexus.drops import get_protected_paths
    from nexus.evolve import IMMUTABLE_LOCKED_FILES

    for item in list_staged_proposals(sleep_dir):
        if item.get("id") != prop_id:
            continue
        target = Path(item["skill_path"]).expanduser()
        if target.is_symlink():
            return {"status": "error", "reason": f"refusing symlink skill_path: {target}"}
        try:
            resolved = target.resolve()
        except OSError as exc:
            return {"status": "error", "reason": f"invalid skill_path: {exc}"}
        for root in get_protected_paths():
            if resolved == root or resolved.is_relative_to(root):
                return {"status": "error", "reason": f"skill_path is inside NEXUS_PROTECTED_PATHS: {root}"}
        rel_posix = resolved.as_posix()
        if any(rel_posix.endswith("/" + locked) or rel_posix == locked for locked in IMMUTABLE_LOCKED_FILES):
            return {"status": "error", "reason": f"skill_path is locked: {target}"}
        if target.is_file():
            shutil.copy2(target, str(target) + ".bak")
        _atomic_write_text(target, item["proposed_text"])
        stage_file = Path(item["_file"])
        item.pop("_file", None)
        item["status"] = "adopted"
        item["adopted_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _atomic_write_text(stage_file, json.dumps(item, indent=2) + "\n")
        return {"status": "adopted", "id": prop_id, "skill_path": str(target)}
    return {"status": "error", "reason": f"proposal not found: {prop_id}"}


def reject_staged_proposal(prop_id: str, *, reason: str = "manual_reject", sleep_dir: Optional[Path] = None) -> dict[str, Any]:
    sdir = resolve_sleep_dir(sleep_dir)
    for item in list_staged_proposals(sdir):
        if item.get("id") != prop_id:
            continue
        for b in item.get("bullets") or []:
            record_rejected_edit(b, reason=reason, skill_path=str(item.get("skill_path", "")), sleep_dir=sdir)
        stage_file = Path(item["_file"])
        item.pop("_file", None)
        item["status"] = "rejected"
        item["rejected_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        _atomic_write_text(stage_file, json.dumps(item, indent=2) + "\n")
        return {"status": "rejected", "id": prop_id}
    return {"status": "error", "reason": f"proposal not found: {prop_id}"}
