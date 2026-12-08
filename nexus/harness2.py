"""Harness²: two-level recursive agent harnessing (arXiv:2610.14224).

Level 1 runs task-level recursion: dual-track Harness Editors propose
overlay edits (general + domain), each proposal is materialized into an
isolated temp overlay and probed, and a Contrastive Composer merges the
behavioral wins into one successor edit list.  Level 2 persists distilled
lessons into a per-domain ``EXPERIENCE.md`` library that later runs inject
into their prompts.

This module is self-contained: it reads ``config/harness/`` directly and
degrades cleanly when that directory (or ``nexus.harness``) is absent, so
it works both standalone and alongside the level-0 harness module.  Zero
external dependencies beyond the Python 3.10+ standard library.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from nexus.assay import build_assay_receipt
from nexus.visualizer import render_panel, strip_ansi, truncate_ansi

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_EXPERIENCE_DIR = Path.home() / ".local" / "state" / "nexus" / "experience"
BUILTIN_HARNESS_DIR = Path(__file__).resolve().parent.parent / "config" / "harness"

EDITABLE_TOP_FILES: frozenset[str] = frozenset(
    {"system_prompt.md", "guardrails.md", "tool_guidance.md", "memory.md"}
)
EDITABLE_SUBDIRS: frozenset[str] = frozenset({"skills", "scripts"})
LOCKED_OVERLAY_NAMES: frozenset[str] = frozenset({"hooks.json"})
VALID_H2_MODES: tuple[str, ...] = ("parallel", "sequential")
VALID_TRACKS: tuple[str, ...] = ("general", "domain")

MAX_OVERLAY_FILE_BYTES = 64 * 1024
MAX_PROMPT_EXCERPT_CHARS = 600
EXPERIENCE_FILENAME = "EXPERIENCE.md"
_PROJECT_MEMORY_REL = ".nexus/memory.md"

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Budget ledger & probe results
# ---------------------------------------------------------------------------


@dataclass
class H2RunLedger:
    """Append-only rollout/token budget for one Harness² task run.

    `record` logs one task-level rollout (reference, candidate probe, or
    composed probe) and its token spend; harness-level spans (proposers,
    composers) are logged with `note`, which spends tokens but never a
    rollout.  `can_spend` gates every further spend and is safe across
    threads.
    """

    rollouts: int = 0
    max_rollouts: int = 12
    tokens_in: int = 0
    tokens_out: int = 0
    max_tokens: int = 120000
    stages: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def can_spend(self) -> bool:
        with self._lock:
            return self.rollouts < self.max_rollouts and (self.tokens_in + self.tokens_out) < self.max_tokens

    def record(
        self,
        stage: str,
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
        detail: str = "",
    ) -> bool:
        """Log one rollout spend; returns False when the budget is already spent."""
        with self._lock:
            if self.rollouts >= max(0, int(self.max_rollouts)):
                return False
            if (self.tokens_in + self.tokens_out) >= max(0, int(self.max_tokens)):
                return False
            self.rollouts += 1
            self.tokens_in += max(0, int(tokens_in))
            self.tokens_out += max(0, int(tokens_out))
            self.stages.append(
                {
                    "stage": str(stage),
                    "rollout_no": self.rollouts,
                    "tokens_in": max(0, int(tokens_in)),
                    "tokens_out": max(0, int(tokens_out)),
                    "detail": str(detail or ""),
                }
            )
            return True

    def note(
        self,
        stage: str,
        detail: str = "",
        *,
        tokens_in: int = 0,
        tokens_out: int = 0,
    ) -> None:
        """Log a non-rollout span (proposer/composer/bookkeeping); tokens still spend."""
        with self._lock:
            self.tokens_in += max(0, int(tokens_in))
            self.tokens_out += max(0, int(tokens_out))
            self.stages.append(
                {
                    "stage": str(stage),
                    "rollout_no": self.rollouts,
                    "tokens_in": max(0, int(tokens_in)),
                    "tokens_out": max(0, int(tokens_out)),
                    "detail": str(detail or ""),
                }
            )

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "rollouts": self.rollouts,
                "max_rollouts": self.max_rollouts,
                "tokens_in": self.tokens_in,
                "tokens_out": self.tokens_out,
                "max_tokens": self.max_tokens,
                "budget_exhausted": not (
                    self.rollouts < self.max_rollouts
                    and (self.tokens_in + self.tokens_out) < self.max_tokens
                ),
                "stages": [dict(row) for row in self.stages],
            }


@dataclass
class ProbeResult:
    """One behavioral probe: a task rollout under a concrete overlay edit set."""

    label: str
    track: str
    edits: list[dict] = field(default_factory=list)
    output: str = ""
    thinking: str = ""
    status: str = "DONE"
    elapsed_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tool_calls: int = 0
    verify_ok: Optional[bool] = None
    verify_detail: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "track": self.track,
            "edits": [dict(e) for e in self.edits],
            "output": self.output,
            "thinking": self.thinking,
            "status": self.status,
            "elapsed_ms": int(self.elapsed_ms),
            "tokens_in": int(self.tokens_in),
            "tokens_out": int(self.tokens_out),
            "tool_calls": int(self.tool_calls),
            "verify_ok": self.verify_ok,
            "verify_detail": self.verify_detail,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Overlay validation & materialization
# ---------------------------------------------------------------------------


def validate_overlay_edit_path(raw_path: str) -> tuple[bool, str]:
    """Return `(ok, reason)` for one proposed overlay-relative edit path."""
    raw = str(raw_path or "")
    if not raw.strip():
        return False, "empty edit path"
    if "\x00" in raw:
        return False, f"NUL byte in edit path: {raw!r}"
    if raw.startswith("/") or raw.startswith("\\"):
        return False, f"absolute edit path rejected: '{raw}'"
    rel = PurePosixPath(raw)
    if rel.is_absolute() or not rel.parts:
        return False, f"invalid edit path: '{raw}'"
    for part in rel.parts:
        if part in ("", ".", ".."):
            return False, f"relative escape ('..') rejected in edit path: '{raw}'"
    if rel.name in LOCKED_OVERLAY_NAMES:
        return False, f"locked overlay file: '{raw}'"
    parts = rel.parts
    if len(parts) == 1:
        if parts[0] in EDITABLE_TOP_FILES:
            return True, ""
        return False, f"top-level edits must be one of {sorted(EDITABLE_TOP_FILES)}: '{raw}'"
    if parts[0] in EDITABLE_SUBDIRS:
        if parts[0] == "skills":
            if len(parts) == 2 and parts[1].lower().endswith(".md"):
                return True, ""
            if len(parts) == 3 and parts[2] == "SKILL.md":
                return True, ""
            return False, f"skills edits must match skills/*.md or skills/*/SKILL.md: '{raw}'"
        if len(parts) == 2 and (parts[1].lower().endswith(".sh") or parts[1].lower().endswith(".py")):
            return True, ""
        return False, f"scripts edits must match scripts/*.sh or scripts/*.py: '{raw}'"
    return False, f"edit path outside editable overlay areas: '{raw}'"


def read_overlay_files(base_dir: Path) -> dict[str, str]:
    """Read the editable text files under `base_dir`; empty dict when missing."""
    base = Path(base_dir)
    files: dict[str, str] = {}
    if not base.is_dir():
        return files
    for root, _dirs, names in os.walk(base, followlinks=False):
        for name in sorted(names):
            src = Path(root) / name
            try:
                if src.is_symlink() or not src.is_file():
                    continue
            except OSError:
                continue
            rel = src.relative_to(base).as_posix()
            ok, _reason = validate_overlay_edit_path(rel)
            if not ok:
                continue  # locked files (hooks.json) and non-editable files never enter prompts
            try:
                data = src.read_bytes()
            except OSError:
                continue
            if len(data) > MAX_OVERLAY_FILE_BYTES:
                continue
            files[rel] = data.decode("utf-8", errors="replace")
    return dict(sorted(files.items()))


def _overlay_symlink_escape(root: Path, dest: Path) -> bool:
    """True when any component from `root` down to `dest` is a symlink."""
    try:
        rel = dest.relative_to(root)
    except ValueError:
        return True
    cur = root
    for part in rel.parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            return True
    return dest.is_symlink()


def apply_overlay_edits(base_dir: Path, edits: list[dict]) -> tuple[Path, list[str]]:
    """Materialize `base_dir` + `edits` into a fresh temp overlay.

    Copies existing regular files from `base_dir` (skipping symlinks and
    every name in `LOCKED_OVERLAY_NAMES`, so probes can never mutate hooks),
    validates every edit path, rejects symlink escapes, applies `write` and
    `replace` edits, and enforces the 64 KiB per-file cap.  Returns
    `(overlay_path, errors)`; the caller cleans up `overlay_path` in a
    `finally` block.
    """
    base = Path(base_dir)
    overlay = Path(tempfile.mkdtemp(prefix="nexus-h2-"))
    errors: list[str] = []

    if base.is_dir():
        # Only editable harness files enter an overlay: hooks.json, secrets,
        # and any other project file can never be probed or mutated.
        for rel, text in read_overlay_files(base).items():
            dst = overlay / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                dst.write_text(text, encoding="utf-8")
                src_file = base / rel
                if src_file.is_file():
                    shutil.copymode(src_file, dst)
            except OSError as exc:
                errors.append(f"copy '{rel}': {exc}")

    for idx, edit in enumerate(edits or []):
        tag = f"edits[{idx}]"
        if not isinstance(edit, dict):
            errors.append(f"{tag}: edit must be an object")
            continue
        raw_path = str(edit.get("path") or "")
        ok, reason = validate_overlay_edit_path(raw_path)
        if not ok:
            errors.append(f"{tag}: {reason}")
            continue
        rel = PurePosixPath(raw_path)
        if (base / rel).is_symlink():
            errors.append(f"{tag}: symlink edit target rejected for '{raw_path}'")
            continue
        dest = overlay.joinpath(*rel.parts)
        if _overlay_symlink_escape(overlay, dest):
            errors.append(f"{tag}: symlink escape rejected for '{raw_path}'")
            continue
        mode = str(edit.get("mode") or "write").strip().lower()
        if mode not in ("write", "replace"):
            errors.append(f"{tag}: mode must be 'write' or 'replace' (got '{mode}')")
            continue
        if mode == "write":
            content = edit.get("content")
            if not isinstance(content, str):
                errors.append(f"{tag}: 'content' must be a string for mode=write")
                continue
            if len(content.encode("utf-8")) > MAX_OVERLAY_FILE_BYTES:
                errors.append(f"{tag}: content exceeds the 64 KiB file cap for '{raw_path}'")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.write_text(content, encoding="utf-8")
                if rel.parts and rel.parts[0] == "scripts":
                    os.chmod(dest, 0o700)
            except OSError as exc:
                errors.append(f"{tag}: cannot write '{raw_path}': {exc}")
            continue
        search = edit.get("search")
        repl = edit.get("replace")
        if not isinstance(search, str) or not isinstance(repl, str):
            errors.append(f"{tag}: 'search' and 'replace' must be strings for mode=replace")
            continue
        if not search:
            errors.append(f"{tag}: 'search' must be non-empty for mode=replace")
            continue
        try:
            current = dest.read_text(encoding="utf-8", errors="replace") if dest.exists() else None
        except OSError as exc:
            errors.append(f"{tag}: cannot read '{raw_path}': {exc}")
            continue
        if current is None:
            errors.append(f"{tag}: replace target '{raw_path}' does not exist")
            continue
        if search not in current:
            errors.append(f"{tag}: search text not found in '{raw_path}'")
            continue
        updated = current.replace(search, repl)
        if len(updated.encode("utf-8")) > MAX_OVERLAY_FILE_BYTES:
            errors.append(f"{tag}: result exceeds the 64 KiB file cap for '{raw_path}'")
            continue
        try:
            dest.write_text(updated, encoding="utf-8")
        except OSError as exc:
            errors.append(f"{tag}: cannot write '{raw_path}': {exc}")

    return overlay, errors


def _normalize_edits(raw: object) -> tuple[list[dict], list[str]]:
    """Coerce a model-proposed edit list into clean `write`/`replace` dicts."""
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], ["'edits' must be a list of objects"]
    edits: list[dict] = []
    errors: list[str] = []
    for idx, item in enumerate(raw):
        tag = f"edits[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{tag}: edit must be an object")
            continue
        path = str(item.get("path") or "").strip()
        ok, reason = validate_overlay_edit_path(path)
        if not ok:
            errors.append(f"{tag}: {reason}")
            continue
        mode = str(item.get("mode") or "write").strip().lower()
        if mode not in ("write", "replace"):
            errors.append(f"{tag}: mode must be 'write' or 'replace' (got '{mode}')")
            continue
        clean: dict = {"path": path, "mode": mode}
        if mode == "write":
            content = item.get("content")
            if not isinstance(content, str):
                errors.append(f"{tag}: 'content' must be a string for mode=write")
                continue
            if len(content.encode("utf-8")) > MAX_OVERLAY_FILE_BYTES:
                errors.append(f"{tag}: content exceeds the 64 KiB file cap")
                continue
            clean["content"] = content
        else:
            search = item.get("search")
            repl = item.get("replace")
            if not isinstance(search, str) or not isinstance(repl, str):
                errors.append(f"{tag}: 'search' and 'replace' must be strings for mode=replace")
                continue
            if not search:
                errors.append(f"{tag}: 'search' must be non-empty for mode=replace")
                continue
            clean["search"] = search
            clean["replace"] = repl
        edits.append(clean)
    return edits, errors


def _apply_edits_inmemory(files: dict[str, str], edits: list[dict]) -> dict[str, str]:
    """Apply validated `write`/`replace` edits to an in-memory file map."""
    out = dict(files)
    for edit in edits or []:
        if not isinstance(edit, dict):
            continue
        path = str(edit.get("path") or "")
        ok, _reason = validate_overlay_edit_path(path)
        if not ok:
            continue
        mode = str(edit.get("mode") or "write").strip().lower()
        if mode == "write":
            out[path] = str(edit.get("content") or "")
        elif mode == "replace":
            current = out.get(path, "")
            search = str(edit.get("search") or "")
            repl = str(edit.get("replace") or "")
            if search and search in current:
                out[path] = current.replace(search, repl)
    return out


# ---------------------------------------------------------------------------
# Resilient parsing, deterministic verification, small helpers
# ---------------------------------------------------------------------------


def _parse_json_object(raw: str) -> dict:
    """Extract a JSON object from raw/fenced/prose-wrapped model output."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("empty response: expected a JSON object")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    for block in _JSON_FENCE_RE.findall(text):
        candidate = block.strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError("could not parse a JSON object from the response")


def _run_verify_cmd(verify_cmd: list[str], workspace: Path, timeout_s: int = 60) -> tuple[bool, str]:
    """Run an optional deterministic verification command in `workspace`."""
    cmd = [str(part) for part in (verify_cmd or []) if str(part)]
    if not cmd:
        return True, ""
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(Path(workspace).expanduser()) if workspace else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=False,
            start_new_session=True,
        )
    except OSError as exc:
        return False, f"verify failed to start: {exc}"
    budget_s = max(1.0, float(timeout_s or 60))
    try:
        out, err = proc.communicate(timeout=budget_s)
    except subprocess.TimeoutExpired:
        # Process-group timeout: kill the whole session, not just the child.
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return False, f"verify timed out after {budget_s:g}s"
    if proc.returncode != 0:
        tail = (err or out or "").strip().splitlines()
        msg = tail[-1][:200] if tail else f"exit code {proc.returncode}"
        return False, f"verify failed (exit {proc.returncode}): {msg}"
    return True, ""


def _new_trace_id(prefix: str = "h2") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _safe_int(val: object, default: int = 0) -> int:
    try:
        return max(0, int(val))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _excerpt(text: str, limit: int = MAX_PROMPT_EXCERPT_CHARS) -> str:
    # strip_ansi first: model output must never inject terminal escapes
    # into a downstream prompt, and prompts must measure honestly.
    flat = " ".join(strip_ansi(str(text or "")).split())
    if len(flat) <= limit:
        return flat
    return flat[: max(1, limit - 1)].rstrip() + "…"


def _clean_evidence(raw: object, limit: int = 8) -> list[str]:
    items: list[object]
    if isinstance(raw, list):
        items = raw
    elif raw:
        items = [raw]
    else:
        return []
    out: list[str] = []
    for item in items:
        flat = " ".join(str(item or "").split())
        if flat:
            out.append(flat[:200])
        if len(out) >= limit:
            break
    return out


def _failed_run(error: str) -> dict:
    return {
        "output": "",
        "status": "FAIL",
        "tokens_in": 0,
        "tokens_out": 0,
        "elapsed_ms": 0,
        "tool_calls": 0,
        "thinking": "",
        "error": str(error or "run failed"),
    }


def _call_role(
    runner_fn: Optional[Callable],
    role: str,
    route: str,
    prompt: str,
    overlay_dir: Optional[Path],
    *,
    workspace: Optional[Path] = None,
) -> dict:
    """Run one delegated span via the injected runner or the live backend.

    Returns the canonical run dict: `output`, `status` ("DONE"|"FAIL"),
    `tokens_in`, `tokens_out`, `elapsed_ms`, `tool_calls`, `thinking`,
    `error`.
    """
    if runner_fn is not None:
        try:
            raw = runner_fn(role, route, prompt, overlay_dir)
        except Exception as exc:  # an injected runner must never crash the engine
            return _failed_run(f"runner_fn raised {type(exc).__name__}: {exc}")
        if not isinstance(raw, dict):
            return _failed_run("runner_fn returned a non-dict result")
        status = str(raw.get("status") or "").strip().upper()
        return {
            "output": str(raw.get("output") or ""),
            "status": "DONE" if status == "DONE" else "FAIL",
            "tokens_in": _safe_int(raw.get("tokens_in")),
            "tokens_out": _safe_int(raw.get("tokens_out")),
            "elapsed_ms": _safe_int(raw.get("elapsed_ms")),
            "tool_calls": _safe_int(raw.get("tool_calls")),
            "thinking": str(raw.get("thinking") or ""),
            "error": str(raw.get("error") or ""),
        }

    # Live backend: lazy import keeps this module standalone-safe.
    try:
        from nexus.backends import execute_route
        from nexus.router import load_routes
    except Exception as exc:
        return _failed_run(f"backend bridge unavailable: {exc}")
    try:
        routes_data = load_routes()
    except Exception as exc:
        return _failed_run(f"route table unavailable: {exc}")
    cfg = (routes_data.get("routes") or {}).get(route)
    if not isinstance(cfg, dict) or not cfg:
        return _failed_run(f"unknown route '{route}'")

    cfg_copy = dict(cfg)
    effective_prompt = prompt
    is_meta_role = str(role or "").strip().lower().startswith(("proposer", "composer"))

    # Worker 1A may extend execute_route with harness-overlay parameters; pass
    # them only when the live signature supports them.
    kwargs: dict = {}
    try:
        params = inspect.signature(execute_route).parameters
    except (TypeError, ValueError):
        params = {}
    if is_meta_role:
        # Proposers and composers must NEVER mutate the live workspace or burn
        # tokens in file-editing tool loops; force read-only JSON-only dispatch.
        cfg_copy["tools"] = False
        if "agent_mode" in params:
            kwargs["agent_mode"] = "plan"
        if "use_harness_context" in params:
            kwargs["use_harness_context"] = False
        effective_prompt = (
            "Do NOT invoke any tools, read files, or modify files on disk. "
            "Reply with ONLY one raw JSON object.\n\n" + prompt
        )
    elif overlay_dir is not None:
        if "harness_overlay" in params:
            kwargs["harness_overlay"] = Path(overlay_dir)
        if "use_harness_context" in params:
            kwargs["use_harness_context"] = True
    elif "use_harness_context" in params:
        kwargs["use_harness_context"] = False

    opt_dir_ctx = (
        tempfile.TemporaryDirectory(prefix="nexus-h2-opt-") if is_meta_role else None
    )
    try:
        if opt_dir_ctx is not None:
            cfg_copy["workdir"] = opt_dir_ctx.name
            if "workdir" in params:
                kwargs["workdir"] = Path(opt_dir_ctx.name)
        elif workspace is not None:
            cfg_copy["workdir"] = str(workspace)
            if "workdir" in params:
                kwargs["workdir"] = Path(workspace)
        try:
            res = execute_route(_new_trace_id(), route, cfg_copy, effective_prompt, **kwargs)
        except TypeError:
            if not kwargs:
                return _failed_run("execute_route rejected the invocation signature")
            try:
                res = execute_route(_new_trace_id(), route, cfg_copy, effective_prompt)
            except Exception as exc:
                return _failed_run(f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            return _failed_run(f"{type(exc).__name__}: {exc}")
    finally:
        if opt_dir_ctx is not None:
            opt_dir_ctx.cleanup()
    status = str(getattr(res, "status", "") or "").strip().upper()
    return {
        "output": str(getattr(res, "output", "") or ""),
        "status": "DONE" if status == "DONE" else "FAIL",
        "tokens_in": _safe_int(getattr(res, "tokens_in", 0)),
        "tokens_out": _safe_int(getattr(res, "tokens_out", 0)),
        "elapsed_ms": _safe_int(getattr(res, "elapsed_ms", 0)),
        "tool_calls": _safe_int(getattr(res, "tool_calls", 0)),
        "thinking": str(getattr(res, "thinking", "") or ""),
        "error": str(getattr(res, "error", "") or ""),
    }


def _record_rollout(ledger: H2RunLedger, stage: str, run: dict) -> None:
    detail = f"status={run.get('status', 'FAIL')}"
    if run.get("error"):
        detail += f" error={str(run['error'])[:160]}"
    ledger.record(
        stage,
        tokens_in=_safe_int(run.get("tokens_in")),
        tokens_out=_safe_int(run.get("tokens_out")),
        detail=detail,
    )


def _note_span(ledger: H2RunLedger, stage: str, run: dict) -> None:
    detail = f"status={run.get('status', 'FAIL')}"
    if run.get("error"):
        detail += f" error={str(run['error'])[:160]}"
    ledger.note(
        stage,
        detail,
        tokens_in=_safe_int(run.get("tokens_in")),
        tokens_out=_safe_int(run.get("tokens_out")),
    )


# ---------------------------------------------------------------------------
# Level 1 prompt builders
# ---------------------------------------------------------------------------


def _render_files_block(files: dict[str, str]) -> str:
    if not files:
        return "(no harness overlay files are currently defined)"
    parts: list[str] = []
    for path in sorted(files):
        parts.append(f"--- FILE: {path} ---")
        parts.append(str(files[path] or ""))
        parts.append(f"--- END FILE: {path} ---")
    return "\n".join(parts)


def _render_reference_block(reference: ProbeResult) -> str:
    if reference.verify_ok is True:
        verify = "PASS"
    elif reference.verify_ok is False:
        verify = f"FAIL ({_excerpt(reference.verify_detail, 200)})"
    else:
        verify = "n/a (no deterministic verifier)"
    return "\n".join(
        [
            f"label: {reference.label}",
            f"status: {reference.status}",
            f"output: {_excerpt(reference.output) or '(empty output)'}",
            f"error: {_excerpt(reference.error, 300) or '(none)'}",
            f"tool calls: {int(reference.tool_calls)}",
            f"tokens: {int(reference.tokens_in)} in / {int(reference.tokens_out)} out",
            f"deterministic verify: {verify}",
        ]
    )


def build_h2_proposer_prompt(
    task: str,
    base_files: dict[str, str],
    reference: ProbeResult,
    *,
    track: str = "general",
    domain: str = "general",
    experience_md: str = "",
    step: int = 1,
) -> str:
    """Build one dual-track Harness Editor proposal prompt.

    `track="general"` targets broad agentic weaknesses (planning order, tool
    misuse, missing verification, error recovery, prompt clarity);
    `track="domain"` targets domain rules, edge cases, schema/output
    contracts, and specialized workflows for `domain`.
    """
    track_key = str(track or "general").strip().lower()
    if track_key not in VALID_TRACKS:
        track_key = "general"
    if track_key == "general":
        persona = (
            "You are the General Harness Editor operating inside a two-level Harness² "
            "engine (arXiv:2610.14224). Improve the agent harness overlay so the task "
            "agent performs better on BROAD agentic weaknesses: planning order, tool "
            "misuse, missing verification steps, weak error recovery, and prompt clarity."
        )
        focus = (
            "Broad harness improvements: system prompt, guardrails, tool guidance, "
            "memory, and generic skills/scripts."
        )
    else:
        persona = (
            f"You are the Domain-Specific Harness Editor operating inside a two-level "
            f"Harness² engine (arXiv:2610.14224). Improve the agent harness overlay for "
            f"the '{domain}' domain: encode domain rules, domain edge cases, "
            "schema/output contracts, and specialized workflows."
        )
        focus = (
            f"Domain improvements for '{domain}': encode domain rules, edge cases, "
            "output contracts, and specialized workflows as overlay edits."
        )

    rules = [
        "Editable paths ONLY:",
        f"  - top-level: {', '.join(sorted(EDITABLE_TOP_FILES))}",
        "  - skills/*.md or skills/<name>/SKILL.md",
        "  - scripts/*.sh or scripts/<name>.py",
        "hooks.json is LOCKED: never propose edits to it.",
        'Each edit is one object {"path", "mode"} where mode is:',
        '  - "write": full new file content in "content"',
        '  - "replace": exact "search" substring -> "replace" text (search must exist verbatim)',
        "Files are capped at 64 KiB. Propose only a few high-value, surgical edits.",
    ]

    sections = [
        persona,
        f"Proposal slot: {int(step)}",
        f"Focus: {focus}",
        "## Task given to the task agent",
        str(task or "").strip(),
        "## Current harness overlay (clean base files)",
        _render_files_block(base_files),
        "## Reference execution trace (base harness, no overlay edits)",
        _render_reference_block(reference),
        "## Edit rules",
        "\n".join(rules),
    ]
    if experience_md and str(experience_md).strip():
        sections.append("## Distilled experience from earlier successful runs (most recent last)")
        sections.append(_excerpt(experience_md, 3000))
    sections.append("## Your job")
    sections.append(
        "Diagnose the single biggest bottleneck the reference trace exposes, then propose "
        "a minimal overlay edit list that fixes it. Prefer surgical edits over rewrites. "
        "Do not invent paths."
    )
    sections.append(
        "Respond with ONE JSON object and no prose:\n"
        '{"track": "' + track_key + '", "diagnosis": "...", "bottleneck": "...", "edits": '
        '[{"path": "...", "mode": "write|replace", "content": "...", "search": "...", "replace": "..."}]}'
    )
    return "\n\n".join(sections)


def build_contrastive_composer_prompt(
    task: str,
    base_files: dict[str, str],
    reference: ProbeResult,
    probes: list[ProbeResult],
    *,
    domain: str = "general",
) -> str:
    """Build the Contrastive Composer prompt over the reference and all probes."""
    probe_blocks: list[str] = []
    for pr in probes:
        if pr.verify_ok is True:
            verify = "PASS"
        elif pr.verify_ok is False:
            verify = f"FAIL ({_excerpt(pr.verify_detail, 200)})"
        else:
            verify = "n/a"
        edit_paths = ", ".join(
            str(e.get("path") or "?") for e in pr.edits if isinstance(e, dict)
        ) or "(none)"
        probe_blocks.append(
            "\n".join(
                [
                    f"### probe {pr.label} (track: {pr.track})",
                    f"status: {pr.status}",
                    f"edits: {edit_paths}",
                    f"output: {_excerpt(pr.output) or '(empty output)'}",
                    f"error: {_excerpt(pr.error, 300) or '(none)'}",
                    f"tool calls: {int(pr.tool_calls)}",
                    f"output tokens: {int(pr.tokens_out)}",
                    f"deterministic verify: {verify}",
                ]
            )
        )

    sections = [
        "You are the Contrastive Composer operating inside a two-level Harness² engine "
        "(arXiv:2610.14224).",
        f"Domain: {domain}",
        "## Task given to the task agent",
        str(task or "").strip(),
        "## Base harness overlay (composed edits are applied relative to THESE files)",
        _render_files_block(base_files),
        "## Reference execution (base harness, no overlay edits)",
        _render_reference_block(reference),
        "## Candidate probes (each ran with its own overlay edits)",
        "\n\n".join(probe_blocks) or "(no valid candidate probes)",
        "## Contrastive rules",
        "\n".join(
            [
                "- Compare each probe AGAINST the reference on behavioral evidence: errors "
                "removed, constraint compliance, conciseness, tool efficiency, and the "
                "deterministic verify result when present.",
                "- Adopt only when at least one probe is demonstrably better than the "
                "reference on that evidence.",
                "- Merge non-conflicting improvements from multiple probes into ONE "
                "successor edit list.",
                "- Resolve conflicting edits (same path, diverging intent) by keeping the "
                "edit with stronger behavioral evidence.",
                "- composed_edits use the same write/replace semantics as proposer edits "
                "and are relative to the base files shown above.",
            ]
        ),
        "Respond with ONE JSON object and no prose:\n"
        '{"adopted": true|false, "contrastive_score_delta": 0.0, "summary": "...", '
        '"evidence": ["..."], "composed_edits": [{"path": "...", "mode": "write|replace", '
        '"content": "...", "search": "...", "replace": "..."}]}',
    ]
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Level 1 engine internals
# ---------------------------------------------------------------------------


def _probe_candidate(
    *,
    label: str,
    track: str,
    task: str,
    task_route: str,
    runner_fn: Optional[Callable],
    ledger: H2RunLedger,
    base_dir: Path,
    prefix_edits: list[dict],
    candidate_edits: list[dict],
    verify: Optional[list[str]],
    workspace: Optional[Path],
) -> ProbeResult:
    """Materialize `prefix_edits + candidate_edits` into a temp overlay and probe it."""
    overlay, apply_errors = apply_overlay_edits(base_dir, list(prefix_edits) + list(candidate_edits))
    try:
        if apply_errors:
            return ProbeResult(
                label=label,
                track=track,
                edits=list(candidate_edits),
                status="INVALID",
                error="; ".join(apply_errors[:3]),
            )
        if not ledger.can_spend():
            ledger.note(label, "skipped: rollout/token budget exhausted")
            return ProbeResult(
                label=label,
                track=track,
                edits=list(candidate_edits),
                status="SKIPPED",
                error="rollout/token budget exhausted",
            )
        run = _call_role(
            runner_fn, "task", task_route, task, overlay, workspace=workspace
        )
        _record_rollout(ledger, label, run)
        pr = ProbeResult(
            label=label,
            track=track,
            edits=list(candidate_edits),
            output=run["output"],
            thinking=run["thinking"],
            status=run["status"],
            elapsed_ms=run["elapsed_ms"],
            tokens_in=run["tokens_in"],
            tokens_out=run["tokens_out"],
            tool_calls=run["tool_calls"],
            error=run["error"],
        )
        if verify is not None:
            pr.verify_ok, pr.verify_detail = _run_verify_cmd(verify, workspace)
        return pr
    finally:
        shutil.rmtree(overlay, ignore_errors=True)


def _materialize_probe_from_run(
    run: Optional[dict],
    *,
    label: str,
    track: str,
    task: str,
    task_route: str,
    runner_fn: Optional[Callable],
    ledger: H2RunLedger,
    base_dir: Path,
    prefix_edits: list[dict],
    verify: Optional[list[str]],
    workspace: Optional[Path],
) -> ProbeResult:
    """Turn one proposer run into a probed candidate (or a recorded invalid skip)."""
    if run is None:
        return ProbeResult(label=label, track=track, status="SKIPPED", error="budget exhausted before dispatch")
    if run["error"] or run["status"] != "DONE":
        return ProbeResult(
            label=label,
            track=track,
            status="FAIL",
            error=run["error"] or f"proposer returned status {run['status']}",
        )
    try:
        parsed = _parse_json_object(run["output"])
    except ValueError as exc:
        return ProbeResult(label=label, track=track, status="INVALID", error=f"unparseable proposer JSON: {exc}")
    candidate_edits, edit_errors = _normalize_edits(parsed.get("edits"))
    if edit_errors:
        return ProbeResult(label=label, track=track, status="INVALID", error="; ".join(edit_errors[:3]))
    if not candidate_edits:
        return ProbeResult(label=label, track=track, status="INVALID", error="proposer proposed no valid edits")
    return _probe_candidate(
        label=label,
        track=track,
        task=task,
        task_route=task_route,
        runner_fn=runner_fn,
        ledger=ledger,
        base_dir=base_dir,
        prefix_edits=prefix_edits,
        candidate_edits=candidate_edits,
        verify=verify,
        workspace=workspace,
    )


def _validate_route_names(
    task_route: str,
    proposer_route: str,
    composer_route: str,
    runner_fn: Optional[Callable],
) -> list[str]:
    """Dry-run config validation: with no injected runner, routes must exist."""
    if runner_fn is not None:
        return []
    try:
        from nexus.router import load_routes

        known = set((load_routes().get("routes") or {}).keys())
    except Exception as exc:
        return [f"route table unavailable: {exc}"]
    errors: list[str] = []
    for label, route in (("task", task_route), ("proposer", proposer_route), ("composer", composer_route)):
        if route not in known:
            errors.append(f"unknown {label} route '{route}'")
    return errors


def _dry_run_summary(
    *,
    task: str,
    domain: str,
    mode_key: str,
    budget: int,
    task_route: str,
    proposer_route: str,
    composer_route: str,
    verify: Optional[list[str]],
    base_files: dict[str, str],
    experience_md: str,
    ledger: H2RunLedger,
    runner_fn: Optional[Callable],
) -> dict:
    """Validate config and simulate a clean trace without calling any backend."""
    sim_output = (
        f"[dry-run] harness2 {mode_key} · budget_k={budget} · task route '{task_route}' · "
        f"proposer '{proposer_route}' · composer '{composer_route}'"
        + (f" · verify: {' '.join(verify)}" if verify else " · verify: (none)")
    )
    reference = ProbeResult(label="reference", track="general", status="DONE", output=sim_output)
    prompts = {
        "proposer_general": build_h2_proposer_prompt(
            task, base_files, reference, track="general", domain=domain, experience_md=experience_md, step=1
        ),
        "proposer_domain": build_h2_proposer_prompt(
            task, base_files, reference, track="domain", domain=domain, experience_md=experience_md, step=1
        ),
        "composer": build_contrastive_composer_prompt(task, base_files, reference, [], domain=domain),
    }
    ledger.note("dry-run", "simulated trace only: no backend calls, no experience writes")
    receipt = build_assay_receipt(
        sim_output,
        ideal_state=task,
        stages=[],
        contrastive=(verify is None),
        target=f"h2:{domain}",
    )
    config_errors = _validate_route_names(task_route, proposer_route, composer_route, runner_fn)
    return {
        "ok": not config_errors,
        "task": task,
        "domain": str(domain),
        "mode": mode_key,
        "budget_k": budget,
        "dry_run": True,
        "adopted": False,
        "final_output": sim_output,
        "composed_edits": [],
        "contrastive_summary": "",
        "evidence": [],
        "reference": reference.to_dict(),
        "probes": [],
        "composed_probe": None,
        "final_verify_ok": None,
        "assay_receipt": receipt,
        "ledger": ledger.to_dict(),
        "experience_path": None,
        "config_errors": config_errors,
        "prompt_previews": {name: prompt[:600] for name, prompt in prompts.items()},
    }


# ---------------------------------------------------------------------------
# Level 1: the two-level task engine
# ---------------------------------------------------------------------------


def run_h2_task(
    task: str,
    *,
    workspace: Path,
    domain: str = "general",
    budget_k: int = 1,
    mode: str = "parallel",
    task_route: str = "code",
    proposer_route: str = "free-reason",
    composer_route: str = "reason",
    verify_cmd: Optional[list[str]] = None,
    dry_run: bool = False,
    max_tokens: int = 120000,
    max_rollouts: Optional[int] = None,
    runner_fn: Optional[Callable] = None,
    base_harness_dir: Optional[Path] = None,
    experience_dir: Optional[Path] = None,
    record_experience: bool = True,
) -> dict:
    """Run one Harness² two-level recursion for `task`.

    `runner_fn(role, route, prompt, overlay_dir) -> dict` injects execution
    for tests; when it is `None` and `not dry_run`, `nexus.backends.execute_route`
    is lazily imported and invoked, passing `harness_overlay` /
    `use_harness_context` when the live signature supports them.

    Returns a JSON-serializable summary dict with the reference probe, all
    candidate probes, the composed probe, the byte-bound Assay receipt
    (`PASS` / `FAIL` / `CONTRASTIVE_PASS` / `UNMEASURED`), the run ledger,
    and the recorded experience path (when a lesson was distilled).
    """
    mode_key = str(mode or "").strip().lower()
    if mode_key not in VALID_H2_MODES:
        raise ValueError(f"invalid H2 mode '{mode}' (expected one of {list(VALID_H2_MODES)})")
    budget = int(budget_k)
    if budget < 1:
        raise ValueError("budget_k must be >= 1")

    verify: Optional[list[str]] = None
    if verify_cmd:
        raw_cmd = [verify_cmd] if isinstance(verify_cmd, str) else list(verify_cmd)
        verify = [str(part) for part in raw_cmd if str(part or "").strip()]
        if not verify:
            verify = None

    effective_max_rollouts = (
        max(1, int(max_rollouts)) if max_rollouts is not None else max(6, budget * 4 + 4)
    )
    effective_max_tokens = max(1, int(max_tokens))
    base_dir = Path(base_harness_dir).expanduser() if base_harness_dir is not None else BUILTIN_HARNESS_DIR
    base_files = read_overlay_files(base_dir)
    experience_md = load_domain_experience(domain, experience_dir=experience_dir)
    ledger = H2RunLedger(max_rollouts=effective_max_rollouts, max_tokens=effective_max_tokens)

    if dry_run:
        return _dry_run_summary(
            task=str(task),
            domain=domain,
            mode_key=mode_key,
            budget=budget,
            task_route=task_route,
            proposer_route=proposer_route,
            composer_route=composer_route,
            verify=verify,
            base_files=base_files,
            experience_md=experience_md,
            ledger=ledger,
            runner_fn=runner_fn,
        )

    workspace_path = Path(workspace).expanduser() if workspace is not None else None
    task_text = str(task)

    # -- Step 1: reference rollout on the clean base harness -----------------
    ref_run = _call_role(
        runner_fn, "task", task_route, task_text, None, workspace=workspace_path
    )
    _record_rollout(ledger, "reference", ref_run)
    reference = ProbeResult(
        label="reference",
        track="general",
        output=ref_run["output"],
        thinking=ref_run["thinking"],
        status=ref_run["status"],
        elapsed_ms=ref_run["elapsed_ms"],
        tokens_in=ref_run["tokens_in"],
        tokens_out=ref_run["tokens_out"],
        tool_calls=ref_run["tool_calls"],
        error=ref_run["error"],
    )
    if verify is not None:
        reference.verify_ok, reference.verify_detail = _run_verify_cmd(verify, workspace_path)

    probes: list[ProbeResult] = []
    composed_probe: Optional[ProbeResult] = None
    composer_summaries: list[str] = []
    evidence: list[str] = []
    active_edits: list[dict] = []
    active_files = dict(base_files)
    accepted = False
    final_output = ref_run["output"]
    final_verify_ok = reference.verify_ok
    final_verify_detail = reference.verify_detail

    def dispatch_proposals(specs: list[tuple[str, int, str]]) -> list[Optional[dict]]:
        """Dispatch proposer spans concurrently; None marks a budget-skipped slot."""
        runs: list[Optional[dict]] = [None] * len(specs)
        futures: list[tuple[int, object]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for idx, (_track, _slot, prompt) in enumerate(specs):
                if not ledger.can_spend():
                    ledger.note(f"proposal-{_track}-{_slot}", "skipped: rollout/token budget exhausted")
                    continue
                futures.append((idx, pool.submit(_call_role, runner_fn, "proposer", proposer_route, prompt, None)))
            for idx, fut in futures:
                run = fut.result()
                runs[idx] = run
                _note_span(ledger, f"proposer-{specs[idx][0]}-{specs[idx][1]}", run)
        return runs

    def run_composer(label: str, current_files: dict[str, str], valid: list[ProbeResult]) -> Optional[dict]:
        if not valid:
            ledger.note(label, "skipped: no valid candidate probes to contrast")
            return None
        if not ledger.can_spend():
            ledger.note(label, "skipped: rollout/token budget exhausted")
            return None
        prompt = build_contrastive_composer_prompt(task_text, current_files, reference, valid, domain=domain)
        run = _call_role(runner_fn, "composer", composer_route, prompt, None)
        _note_span(ledger, label, run)
        if run["status"] != "DONE" or run["error"]:
            ledger.note(label, f"composer failed: {run['error'] or run['status']}")
            return None
        try:
            return _parse_json_object(run["output"])
        except ValueError as exc:
            ledger.note(label, f"unparseable composer JSON: {exc}")
            return None

    def try_adopt(label: str, composed: Optional[dict], prefix_edits: list[dict]) -> bool:
        """Materialize + probe the composed successor; accept on a behavioral win."""
        nonlocal accepted, composed_probe, active_edits, active_files
        nonlocal final_output, final_verify_ok, final_verify_detail
        adopted_flag = bool((composed or {}).get("adopted"))
        edits, edit_errors = _normalize_edits((composed or {}).get("composed_edits"))
        if not adopted_flag or not edits or edit_errors:
            ledger.note(label, "composer did not adopt a valid successor edit list")
            return False
        pr = _probe_candidate(
            label=label,
            track="composed",
            task=task_text,
            task_route=task_route,
            runner_fn=runner_fn,
            ledger=ledger,
            base_dir=base_dir,
            prefix_edits=prefix_edits,
            candidate_edits=edits,
            verify=verify,
            workspace=workspace_path,
        )
        composed_probe = pr
        if pr.status != "DONE" or pr.verify_ok is False:
            reason = f"status={pr.status}" + (" · deterministic verify FAIL" if pr.verify_ok is False else "")
            ledger.note(label, f"composed probe rejected ({reason})")
            return False
        accepted = True
        active_edits = prefix_edits + edits
        active_files = _apply_edits_inmemory(active_files, edits)
        final_output = pr.output
        final_verify_ok, final_verify_detail = pr.verify_ok, pr.verify_detail
        summary = str((composed or {}).get("summary") or "").strip()
        if summary:
            composer_summaries.append(summary)
        evidence.extend(_clean_evidence((composed or {}).get("evidence")))
        return True

    if mode_key == "parallel":
        # Step 2: dispatch budget_k general + budget_k domain proposals.
        specs: list[tuple[str, int, str]] = []
        for slot in range(budget):
            for track in VALID_TRACKS:
                prompt = build_h2_proposer_prompt(
                    task_text,
                    base_files,
                    reference,
                    track=track,
                    domain=domain,
                    experience_md=experience_md,
                    step=slot + 1,
                )
                specs.append((track, slot + 1, prompt))
        runs = dispatch_proposals(specs)
        # Step 3: materialize each valid proposal, probe it, clean up in finally.
        for (track, slot, _prompt), run in zip(specs, runs):
            pr = _materialize_probe_from_run(
                run,
                label=f"probe-{track}-{slot}",
                track=track,
                task=task_text,
                task_route=task_route,
                runner_fn=runner_fn,
                ledger=ledger,
                base_dir=base_dir,
                prefix_edits=[],
                verify=verify,
                workspace=workspace_path,
            )
            probes.append(pr)
        # Step 4: contrastively compose one successor from all valid probes.
        composed = run_composer("composer", base_files, [p for p in probes if p.status == "DONE"])
        try_adopt("composed", composed, [])
        all_edits = active_edits
    else:
        # Sequential mode: iterate steps against the current active overlay,
        # carrying accepted composed edits forward within the task.
        for step in range(1, budget + 1):
            if not ledger.can_spend():
                ledger.note(f"step-{step}", "stopped: rollout/token budget exhausted")
                break
            step_specs: list[tuple[str, int, str]] = []
            for track in VALID_TRACKS:
                prompt = build_h2_proposer_prompt(
                    task_text,
                    active_files,
                    reference,
                    track=track,
                    domain=domain,
                    experience_md=experience_md,
                    step=step,
                )
                step_specs.append((track, step, prompt))
            step_runs = dispatch_proposals(step_specs)
            step_valid: list[ProbeResult] = []
            for (track, slot, _prompt), run in zip(step_specs, step_runs):
                pr = _materialize_probe_from_run(
                    run,
                    label=f"probe-{track}-s{step}",
                    track=track,
                    task=task_text,
                    task_route=task_route,
                    runner_fn=runner_fn,
                    ledger=ledger,
                    base_dir=base_dir,
                    prefix_edits=list(active_edits),
                    verify=verify,
                    workspace=workspace_path,
                )
                probes.append(pr)
                if pr.status == "DONE":
                    step_valid.append(pr)
            composed = run_composer(f"composer-s{step}", active_files, step_valid)
            try_adopt(f"composed-s{step}", composed, list(active_edits))
        all_edits = active_edits

    # -- Step 5: byte-bound Assay receipt ------------------------------------
    contrastive_summary = " | ".join(s for s in composer_summaries if s.strip())
    stages: list[dict] = []
    if verify is not None:
        rollout_ok = bool(accepted or reference.status == "DONE")
        verify_passed = (final_verify_ok is True) and rollout_ok
        detail = final_verify_detail or (
            "deterministic verify exit 0" if final_verify_ok else "deterministic verify failed"
        )
        err = ""
        if final_verify_ok is False:
            err = final_verify_detail or "verify failed"
        elif not rollout_ok:
            err = reference.error or f"rollout failed ({reference.status})"
        stages.append(
            {
                "name": "verify",
                "passed": verify_passed,
                "skipped": False,
                "detail": detail,
                "error": err,
            }
        )
    elif accepted:
        stages.append(
            {
                "name": "contrastive-compose",
                "passed": True,
                "skipped": False,
                "detail": contrastive_summary[:200]
                or "contrastive behavioral win over the reference rollout",
                "error": "",
            }
        )
    receipt = build_assay_receipt(
        final_output,
        ideal_state=task_text,
        stages=stages,
        contrastive=(verify is None),
        target=f"h2:{domain}",
    )

    # -- Step 6: distill the win into the Level-2 experience library ----------
    experience_path: Optional[str] = None
    if accepted and record_experience and receipt["status"] in ("PASS", "CONTRASTIVE_PASS"):
        recorded = reflect_and_record_experience(
            domain,
            task=task_text,
            summary=contrastive_summary or "contrastive harness improvement accepted",
            edits=all_edits,
            evidence=evidence,
            status=receipt["status"],
            experience_dir=experience_dir,
        )
        if recorded is not None:
            experience_path = str(recorded)

    # -- Step 7: rich JSON-serializable summary ------------------------------
    run_ok = (
        receipt["status"] == "PASS"
        if verify is not None
        else bool(accepted or reference.status == "DONE")
    )
    return {
        "ok": run_ok,
        "task": task_text,
        "domain": str(domain),
        "mode": mode_key,
        "budget_k": budget,
        "dry_run": False,
        "adopted": bool(accepted),
        "final_output": final_output,
        "composed_edits": all_edits,
        "contrastive_summary": contrastive_summary,
        "evidence": evidence[:8],
        "reference": reference.to_dict(),
        "probes": [p.to_dict() for p in probes],
        "composed_probe": composed_probe.to_dict() if composed_probe is not None else None,
        "final_verify_ok": final_verify_ok,
        "assay_receipt": receipt,
        "ledger": ledger.to_dict(),
        "experience_path": experience_path,
    }


def auto_heal_turn(
    task: str,
    *,
    workspace: Path,
    failed_output: str,
    failed_error: str = "",
    tool_calls: int = 0,
    verify_cmd: Optional[list[str]] = None,
    verify_ok: Optional[bool] = None,
    verify_detail: str = "",
    domain: str = "general",
    task_route: str = "code",
    route_cfg: Optional[dict] = None,
    proposer_route: str = "free-reason",
    composer_route: str = "reason",
    on_stream: Optional[Callable[[str, str], None]] = None,
    runner_fn: Optional[Callable] = None,
    base_harness_dir: Optional[Path] = None,
    experience_dir: Optional[Path] = None,
    trace_id: Optional[str] = None,
    parent_id: Optional[str] = None,
    events_path: Optional[Path] = None,
    emit_stderr: bool = False,
    cancel_event: Optional[object] = None,
) -> dict:
    """Run one lightweight in-loop Harness^2 Propose->Compose->Retry recovery.

    Called automatically inside ``execute_route`` when a build-mode turn fails
    its project ``verify_cmd`` or exits with an error. Streams progress via
    ``on_stream("tool", ...)`` and records proven recoveries to ``EXPERIENCE.md``.
    """
    ws = Path(workspace).expanduser()
    base_dir = Path(base_harness_dir) if base_harness_dir is not None else BUILTIN_HARNESS_DIR
    base_files = read_overlay_files(base_dir)
    exp_md = load_domain_experience(domain, experience_dir=experience_dir)

    def _emit_step(msg: str) -> None:
        if on_stream is not None:
            try:
                on_stream("tool", f"harness² · {msg}")
            except Exception:
                pass

    reference = ProbeResult(
        label="reference",
        track="general",
        output=str(failed_output or ""),
        status="FAIL" if (failed_error or verify_ok is False) else "DONE",
        tool_calls=max(0, int(tool_calls)),
        verify_ok=verify_ok,
        verify_detail=str(verify_detail or ""),
        error=str(failed_error or ""),
    )

    _emit_step("proposing general + domain overlay fixes…")
    proposals: list[tuple[str, list[dict], str]] = []
    prompts = [
        (
            track,
            build_h2_proposer_prompt(
                task, base_files, reference, track=track, domain=domain, experience_md=exp_md
            ),
        )
        for track in ("general", "domain")
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            (track, pool.submit(_call_role, runner_fn, "proposer", proposer_route, p, None))
            for track, p in prompts
        ]
        for track, fut in futs:
            run = fut.result()
            if run.get("status") != "DONE" or not str(run.get("output") or "").strip():
                continue
            try:
                parsed = _parse_json_object(run["output"])
            except ValueError:
                continue
            edits, errs = _normalize_edits(parsed.get("edits"))
            if edits and not errs:
                proposals.append((track, edits, str(parsed.get("diagnosis") or "").strip()))

    composed_edits: list[dict] = []
    summary = ""
    if len(proposals) == 1:
        composed_edits = proposals[0][1]
        summary = proposals[0][2] or f"{proposals[0][0]} track overlay fix"
    elif len(proposals) >= 2:
        _emit_step("composing general + domain overlay edits…")
        seen_paths: set[str] = set()
        for _track, edits, diag in proposals:
            for edit in edits:
                if edit["path"] not in seen_paths:
                    composed_edits.append(edit)
                    seen_paths.add(edit["path"])
            if diag:
                summary = f"{summary}; {diag}".strip("; ")
        # Optionally refine merged edits through composer_route.
        if runner_fn is not None or len(proposals) >= 2:
            fake_probes = [
                ProbeResult(label=f"probe-{t}-1", track=t, edits=e, output=d or "proposed")
                for t, e, d in proposals
            ]
            c_prompt = build_contrastive_composer_prompt(
                task, base_files, reference, fake_probes, domain=domain
            )
            c_run = _call_role(runner_fn, "composer", composer_route, c_prompt, None)
            if c_run.get("status") == "DONE" and c_run.get("output"):
                try:
                    c_obj = _parse_json_object(c_run["output"])
                    c_edits, c_errs = _normalize_edits(c_obj.get("composed_edits"))
                    if c_edits and not c_errs:
                        composed_edits = c_edits
                    if c_obj.get("summary"):
                        summary = str(c_obj["summary"]).strip()
                except ValueError:
                    pass

    failure_context = (verify_detail or failed_error or failed_output)[:1800].strip()
    repair_prompt = (
        f"{task}\n\n"
        "[Harness² Auto-Repair] The previous attempt failed verification. "
        "Fix the exact failure below and verify before finishing:\n"
        f"{failure_context}"
    )

    overlay, apply_errors = apply_overlay_edits(base_dir, composed_edits)
    try:
        if apply_errors:
            overlay_arg: Optional[Path] = None
        else:
            overlay_arg = overlay
        _emit_step(
            f"retrying with composed overlay ({len(composed_edits)} edit(s))…"
            if overlay_arg is not None and composed_edits
            else "retrying with failure diagnosis…"
        )
        retry_res = None
        if runner_fn is not None:
            retry_run = _call_role(
                runner_fn, "task", task_route, repair_prompt, overlay_arg, workspace=ws
            )
            retry_status = retry_run.get("status", "FAIL")
            retry_output = str(retry_run.get("output") or "")
        else:
            from nexus.backends import execute_route
            from nexus.router import load_routes

            cfg = dict(route_cfg) if isinstance(route_cfg, dict) else {}
            if not cfg:
                cfg = dict((load_routes().get("routes") or {}).get(task_route) or {})
            exec_kwargs: dict = {
                "workdir": ws,
                "agent_mode": "build",
                "harness_overlay": overlay_arg,
                "use_harness_context": True,
                "on_stream": on_stream,
                "emit_stderr": emit_stderr,
                "cancel_event": cancel_event,
                "_h2_depth": 1,
            }
            if parent_id:
                exec_kwargs["parent_id"] = parent_id
            if events_path is not None:
                exec_kwargs["events_path"] = events_path
            retry_res = execute_route(
                trace_id or _new_trace_id(),
                task_route,
                cfg,
                repair_prompt,
                **exec_kwargs,
            )
            retry_status = str(getattr(retry_res, "status", "FAIL"))
            retry_output = str(getattr(retry_res, "output", "") or "")

        final_v_ok: Optional[bool] = None
        final_v_detail = ""
        if verify_cmd:
            final_v_ok, final_v_detail = _run_verify_cmd(list(verify_cmd), ws, timeout_s=90)
            _emit_step(
                f"verify after repair ({'PASS' if final_v_ok else 'FAIL'}): {' '.join(verify_cmd)}"
            )

        recovered = retry_status == "DONE" and (final_v_ok is not False)
        applied_edits = list(composed_edits) if (overlay_arg is not None and composed_edits) else []
        exp_path: Optional[str] = None
        if recovered and applied_edits:
            rec_status = "PASS" if verify_cmd else "CONTRASTIVE_PASS"
            saved = reflect_and_record_experience(
                domain,
                task=task,
                summary=summary or "Harness² auto-heal resolved verification failure",
                edits=applied_edits,
                evidence=[
                    f"verify_ok={final_v_ok}" if verify_cmd else "retry succeeded",
                    (final_v_detail or summary or "recovered")[:160],
                ],
                status=rec_status,
                experience_dir=experience_dir,
            )
            if saved is not None:
                exp_path = str(saved)
                _emit_step(f"saved lesson -> {saved.name} ({domain})")

        return {
            "recovered": recovered,
            "status": retry_status,
            "output": retry_output,
            "result": retry_res,
            "verify_ok": final_v_ok,
            "verify_detail": final_v_detail,
            "edits": composed_edits,
            "summary": summary,
            "experience_path": exp_path,
        }
    finally:
        shutil.rmtree(overlay, ignore_errors=True)


# ---------------------------------------------------------------------------
# Level 2: continual improvement library (EXPERIENCE.md)
# ---------------------------------------------------------------------------


def resolve_experience_dir(path: Optional[Path] = None) -> Path:
    """Resolve the experience library root (`NEXUS_EXPERIENCE_DIR` overrides)."""
    if path is not None:
        return Path(path).expanduser()
    env_dir = os.environ.get("NEXUS_EXPERIENCE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return DEFAULT_EXPERIENCE_DIR


def _domain_slug(domain: str) -> str:
    """Sanitize a domain name to a safe lowercase `[a-z0-9_-]+` slug."""
    raw = str(domain or "").strip().lower()
    slug = _SLUG_RE.sub("-", raw).strip("-")
    return slug or "general"


def load_domain_experience(domain: str, *, experience_dir: Optional[Path] = None, max_chars: int = 3000) -> str:
    """Return the tail (most recent) of a domain's EXPERIENCE.md, capped."""
    cap = max(0, int(max_chars))
    if cap == 0:
        return ""
    target = resolve_experience_dir(experience_dir) / _domain_slug(domain) / EXPERIENCE_FILENAME
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = text.strip()
    if len(text) <= cap:
        return text
    tail = text[-cap:]
    nl = tail.find("\n")
    if 0 <= nl < len(tail) - 1:
        tail = tail[nl + 1 :]
    return tail.strip()


def _split_lessons(text: str) -> list[str]:
    """Split an EXPERIENCE.md into `## Lesson` sections (oldest first)."""
    sections: list[str] = []
    current: list[str] = []
    for line in str(text or "").splitlines():
        if line.startswith("## Lesson"):
            if current:
                sections.append("\n".join(current).strip("\n"))
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append("\n".join(current).strip("\n"))
    return [s for s in sections if s.strip()]


def reflect_and_record_experience(
    domain: str,
    *,
    task: str,
    summary: str,
    edits: list[dict],
    evidence: list[str],
    status: str,
    experience_dir: Optional[Path] = None,
    max_entries: int = 20,
) -> Optional[Path]:
    """Record one distilled lesson; only `PASS`/`CONTRASTIVE_PASS` runs qualify."""
    if str(status or "").strip().upper() not in ("PASS", "CONTRASTIVE_PASS"):
        return None
    slug = _domain_slug(domain)
    target_dir = resolve_experience_dir(experience_dir) / slug
    target = target_dir / EXPERIENCE_FILENAME
    try:
        existing = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
    except OSError:
        existing = ""

    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    task_line = " ".join(str(task or "").split())
    summary_line = " ".join(str(summary or "").split())
    files_line = ", ".join(
        str(e.get("path") or "") for e in (edits or []) if isinstance(e, dict) and e.get("path")
    )
    ev_items = [" ".join(str(x).split()) for x in (evidence or []) if str(x or "").strip()]
    lines = [
        f"## Lesson {stamp} [{str(status).strip().upper()}]",
        f"- **Task:** {task_line or '(unnamed task)'}",
        f"- **Summary:** {summary_line or '(no summary)'}",
        f"- **Edited Files:** {files_line or '(none)'}",
    ]
    if ev_items:
        lines.append("- **Evidence:** " + "; ".join(ev_items[:8]))
    entry = "\n".join(lines)

    sections = _split_lessons(existing)
    sections.append(entry)
    keep = max(1, int(max_entries))
    if len(sections) > keep:
        sections = sections[-keep:]  # trim the oldest entries beyond max_entries
    payload = "\n\n".join(sections) + "\n"

    target_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{EXPERIENCE_FILENAME}.", dir=str(target_dir))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    return target


def list_experience_domains(experience_dir: Optional[Path] = None) -> list[dict]:
    """List domains with entry counts, byte sizes, and file paths."""
    root = resolve_experience_dir(experience_dir)
    try:
        entries = sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    except OSError:
        return []
    out: list[dict] = []
    for d in entries:
        target = d / EXPERIENCE_FILENAME
        if not target.is_file():
            continue
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out.append(
            {
                "domain": d.name,
                "entries": text.count("## Lesson"),
                "bytes": len(text.encode("utf-8")),
                "path": str(target),
            }
        )
    return out


def _protected_workspace_roots() -> list[Path]:
    roots = [Path.home() / ".gemini", Path.home() / "Sync" / "antigravity"]
    try:
        from nexus.drops import get_protected_paths

        roots.extend(get_protected_paths())
    except Exception:
        pass
    return roots


def _is_protected_workspace(workspace: Path) -> bool:
    target = Path(workspace).expanduser().resolve()
    for root in _protected_workspace_roots():
        try:
            target.relative_to(Path(root).expanduser().resolve())
            return True
        except ValueError:
            continue
    return False


def promote_experience(
    domain: str,
    *,
    workspace: Optional[Path] = None,
    write_project: bool = False,
    experience_dir: Optional[Path] = None,
) -> dict:
    """Read a domain's distilled lessons; optionally promote them into a project.

    With `write_project=True` and a `workspace`, atomically appends/writes
    `<workspace>/.nexus/memory.md` — but never mutates global `~/.gemini/`,
    `~/Sync/antigravity/`, or any `NEXUS_PROTECTED_PATHS` entry.
    """
    slug = _domain_slug(domain)
    source = resolve_experience_dir(experience_dir) / slug / EXPERIENCE_FILENAME
    result: dict = {
        "ok": False,
        "domain": slug,
        "experience_path": str(source),
        "entries": 0,
        "bytes": 0,
        "excerpt": "",
        "written": False,
        "target": "",
        "error": "",
    }
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        result["error"] = f"experience library unreadable: {exc}"
        return result
    result["entries"] = text.count("## Lesson")
    result["bytes"] = len(text.encode("utf-8"))
    result["excerpt"] = text.strip()[:400]
    result["ok"] = True
    if not text.strip():
        result["error"] = "no recorded experience for this domain"
        return result
    if not write_project:
        return result
    if workspace is None:
        result["error"] = "write_project=True requires a workspace path"
        return result
    ws = Path(workspace).expanduser()
    if ws.is_symlink() or _is_protected_workspace(ws):
        result["ok"] = False
        result["error"] = "refusing to write into a protected path"
        return result
    target_dir = ws / ".nexus"
    target = target_dir / "memory.md"
    if target_dir.is_symlink() or target.is_symlink():
        result["ok"] = False
        result["error"] = "refusing symlink target under .nexus"
        return result
    if _is_protected_workspace(target_dir):
        result["ok"] = False
        result["error"] = "refusing to write into a protected path"
        return result
    existing = ""
    if target.is_file():
        try:
            existing = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            result["ok"] = False
            result["error"] = f"cannot read existing project memory: {exc}"
            return result
    section = f"\n# Nexus promoted experience: {slug}\n\n{text.strip()}\n"
    payload = (existing.rstrip("\n") + "\n" + section) if existing.strip() else section.lstrip("\n")
    tmp_path: Optional[Path] = None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".memory.md.", dir=str(target_dir))
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, target)
    except BaseException as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        if isinstance(exc, OSError):
            result["ok"] = False
            result["error"] = f"cannot write project memory: {exc}"
            return result
        raise
    result["written"] = True
    result["target"] = str(target)
    return result


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def render_h2_summary(result: dict, *, width: int = 88) -> str:
    """Render one Harness² run summary as an exact-width panel."""
    w = max(56, min(120, int(width or 88)))
    inner = w - 4
    res = result if isinstance(result, dict) else {}
    receipt = res.get("assay_receipt") or {}
    ledger = res.get("ledger") or {}

    def row(text: str) -> str:
        return truncate_ansi(strip_ansi(str(text)), inner, "…")

    lines = [
        row(f"task: {res.get('task', '')}"),
        row(
            f"domain: {res.get('domain', '')} · mode: {res.get('mode', '')}"
            f" · budget_k: {res.get('budget_k', 0)}{' · dry-run' if res.get('dry_run') else ''}"
        ),
        row(
            f"status: {receipt.get('status', 'UNMEASURED')}"
            f" · adopted: {'yes' if res.get('adopted') else 'no'}"
            f" · verify: {res.get('final_verify_ok') if res.get('final_verify_ok') is not None else 'n/a'}"
        ),
        row(f"output: {_excerpt(res.get('final_output', ''), 140) or '(none)'}"),
        row(
            f"probes: {len(res.get('probes') or [])}"
            f" · composed edits: {len(res.get('composed_edits') or [])}"
            f" · rollouts: {ledger.get('rollouts', 0)}/{ledger.get('max_rollouts', 0)}"
        ),
        row(
            f"tokens: {ledger.get('tokens_in', 0)} in · {ledger.get('tokens_out', 0)} out"
            f" · budget: {ledger.get('max_tokens', 0)}"
        ),
    ]
    for ev in (res.get("evidence") or [])[:3]:
        lines.append(row(f"• {_excerpt(ev, inner - 4)}"))
    summary = str(res.get("contrastive_summary") or "")
    if summary:
        lines.append(row(f"summary: {_excerpt(summary, 160)}"))
    footer = f"{receipt.get('schema', 'nexus-assay/v1')} · {str(receipt.get('subject_sha256', ''))[:12]}"
    return render_panel(lines, title="HARNESS² RUN", footer=footer, width=w)


def render_experience_summary(
    domains: list[dict],
    *,
    domain_text: str = "",
    domain: str = "",
    width: int = 88,
) -> str:
    """Render the experience library (domains and/or one domain's recent lessons)."""
    w = max(56, min(120, int(width or 88)))
    inner = w - 4

    def row(text: str) -> str:
        return truncate_ansi(strip_ansi(str(text)), inner, "…")

    lines: list[str] = []
    if domain:
        lines.append(row(f"domain: {domain}"))
    entries = domains if isinstance(domains, list) else []
    if not entries and not domain_text:
        lines.append(row("(no experience recorded yet)"))
    for d in entries:
        if isinstance(d, dict):
            lines.append(row(f"{d.get('domain', '?')}: {d.get('entries', 0)} lessons · {d.get('bytes', 0)} B"))
    if domain_text:
        tail_lines = [ln for ln in str(domain_text).splitlines() if ln.strip()][-6:]
        if tail_lines:
            lines.append(row("recent lessons:"))
            for ln in tail_lines:
                lines.append(row(_excerpt(ln, inner)))
    return render_panel(lines, title="HARNESS² EXPERIENCE", footer="experience library", width=w)
