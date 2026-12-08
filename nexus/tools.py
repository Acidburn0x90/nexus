"""Built-in ReAct agent tool suite and plan/build permission gate for Nexus.

The tools are sandboxed to a workspace root and split into read-only and write
groups. ``plan`` mode exposes only read-only tools and deterministically blocks
mutating shell commands; ``build`` mode exposes the full suite. Every path is
resolved against the workspace, and secrets, git metadata, lockfiles, protected
trees, and locked harness security files are refused on the relevant operation.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from nexus.drops import SEND_FILE_TOOL_SCHEMA, get_protected_paths, write_drop_file

AGENT_MODES: tuple[str, ...] = ("build", "plan")
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"read_file", "list_dir", "glob_files", "grep_search", "load_skill"}
)
WRITE_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "send_file"})
IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "dist",
        "build",
    }
)
BLOCKED_READ_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "package-lock.json",
        "Cargo.lock",
        "poetry.lock",
        "uv.lock",
        "pnpm-lock.yaml",
        "yarn.lock",
    }
)

MAX_READ_LINES = 200
MAX_READ_CHARS = 16 * 1024
MAX_LIST_ENTRIES = 500
MAX_GLOB_RESULTS = 500
MAX_GREP_MATCHES = 500
MAX_COMMAND_OUTPUT = 8192
MAX_WRITE_BYTES = 524288
MAX_GREP_FILE_BYTES = 200 * 1024
DEFAULT_COMMAND_TIMEOUT = 30

_SECRET_SUFFIXES = (".pem", ".key")
_SECRET_NAMES = frozenset({"id_rsa", "id_ed25519"})
_SECRET_MARKERS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH", "CREDENTIAL")

# Harness security kernel files that an agent must never rewrite, even in build mode.
_LOCKED_WRITE_FILES = frozenset(
    {
        "config/sim_policy.json",
        "config/harness/hooks.json",
        "config/evals/routing_benchmark.json",
        "config/evals/core_quality_benchmark.json",
        "nexus/sim.py",
        "nexus/evolve.py",
        "nexus/drops.py",
        "nexus/assay.py",
        "nexus/errata.py",
        "nexus/contract.py",
        "nexus/harness.py",
        "nexus/harness2.py",
        "nexus/tools.py",
        "nexus/airlock.py",
        "nexus/sleep.py",
        "nexus/trials.py",
        "nexus/probe_refine.py",
        "nexus/shadow_prefill.py",
    }
)
_LOCKED_WRITE_PREFIXES = ("config/policies/", "config/evals/")

_PLAN_BLOCKED_COMMANDS = frozenset(
    {
        "rm",
        "mv",
        "cp",
        "chmod",
        "chown",
        "dd",
        "sudo",
        "pkexec",
        "doas",
        "tee",
        "apt",
        "pacman",
    }
)
_PLAN_BLOCKED_GIT = frozenset(
    {
        "commit",
        "push",
        "reset",
        "checkout",
        "clean",
        "merge",
        "rebase",
        "apply",
    }
)
_PYTHON_WRITE_HINTS = re.compile(
    r"open\(|write_text|write_bytes|\.write\(|unlink\(|rmtree\(|os\.remove|shutil\.",
)


def normalize_agent_mode(raw: Optional[str]) -> str:
    """Return a canonical agent mode, defaulting to ``build``."""
    if raw is None:
        return "build"
    value = str(raw).strip().lower()
    if not value:
        return "build"
    if value in AGENT_MODES:
        return value
    raise ValueError(f"unknown agent mode: {raw!r} (expected one of {AGENT_MODES})")


# ---------------------------------------------------------------------------
# Path and environment guards
# ---------------------------------------------------------------------------


def _workspace_root(workspace: Path) -> Path:
    return Path(workspace).expanduser().resolve()


def _resolve_workspace_path(
    workspace: Path, raw_path: str, *, allow_missing: bool = False
) -> tuple[Optional[Path], Optional[str]]:
    """Resolve ``raw_path`` inside ``workspace``; return ``(path, error)``.

    Rejects empty paths, NUL bytes, traversal outside the workspace, and
    symlinks (including parent-directory symlinks) whose target escapes it.
    """
    if not isinstance(raw_path, (str, os.PathLike)):
        return None, "path must be a string"
    raw = str(raw_path).strip()
    if not raw:
        return None, "path is required"
    if "\x00" in raw:
        return None, "path contains a NUL byte"

    root = _workspace_root(workspace)
    if not allow_missing and not root.exists():
        return None, f"workspace does not exist: {root}"

    candidate = Path(raw).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()

    if resolved != root and not resolved.is_relative_to(root):
        return None, f"path escapes workspace: {raw!r}"
    if not allow_missing and not resolved.exists():
        return None, f"path does not exist: {raw!r}"
    return resolved, None


def _relative_posix(root: Path, resolved: Path) -> str:
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        return resolved.name
    text = rel.as_posix()
    return text or "."


def _is_secret_or_locked(
    rel_path: str, resolved: Path, *, for_write: bool
) -> Optional[str]:
    """Return a refusal reason when the path is secret or locked, else ``None``."""
    posix = str(rel_path).replace("\\", "/").strip("/")
    parts = [part for part in posix.split("/") if part]
    name = resolved.name
    lower = name.lower()

    if any(part == ".git" for part in parts) or name == ".git":
        return "git metadata is locked"
    if lower == ".env" or lower.startswith(".env.") or name in _SECRET_NAMES:
        return f"secret file is blocked: {name}"
    if lower.endswith(_SECRET_SUFFIXES):
        return f"secret key material is blocked: {name}"
    if not for_write and name in BLOCKED_READ_NAMES:
        return f"lockfile reads are blocked: {name}"
    if not for_write:
        return None

    if posix in _LOCKED_WRITE_FILES or any(
        posix == prefix.rstrip("/") or posix.startswith(prefix)
        for prefix in _LOCKED_WRITE_PREFIXES
    ):
        return f"harness security file is locked: {posix}"

    try:
        protected_roots = get_protected_paths()
    except OSError:
        protected_roots = []
    for root in protected_roots:
        if resolved == root or resolved.is_relative_to(root):
            return f"path is inside NEXUS_PROTECTED_PATHS: {root}"
    return None


_PLAN_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_PLAN_SHELL_WRAPPERS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_PLAN_UNQUOTED_BG_RE = re.compile(r"(?<![>&<])&(?!&|>)")


def _split_command_segments(command: str) -> list[str]:
    return [
        segment.strip()
        for segment in re.split(r"\|\||&&|;|\n|\||(?<![>&<])&(?!&|>)", command)
        if segment.strip()
    ]


def _strip_harmless_redirects(command: str) -> str:
    scrubbed = re.sub(r"\d*>>?\s*/dev/null", "", command)
    scrubbed = re.sub(r"&>>?\s*/dev/null", "", scrubbed)
    scrubbed = re.sub(r"\b[12]>&[12]\b", "", scrubbed)
    return scrubbed


def _is_plan_command_blocked(command: str) -> Optional[str]:
    """Return a reason when ``command`` mutates state in plan mode, else ``None``."""
    if not isinstance(command, str) or not command.strip():
        return "empty command is not allowed in plan mode"
    if "\x00" in command:
        return "command contains a NUL byte"
    if "$(" in command or "`" in command:
        return "plan mode blocks command substitution"
    if _PLAN_UNQUOTED_BG_RE.search(command):
        return "plan mode blocks background command chaining"

    for segment in _split_command_segments(command):
        tokens = segment.split()
        while tokens and _PLAN_ENV_ASSIGN_RE.match(tokens[0]):
            tokens.pop(0)
        if not tokens:
            continue
        head = os.path.basename(tokens[0])
        while head in {"env", "command", "builtin", "nohup", "timeout"} and len(tokens) > 1:
            tokens.pop(0)
            while tokens and (tokens[0].startswith("-") or _PLAN_ENV_ASSIGN_RE.match(tokens[0])):
                tokens.pop(0)
            if not tokens:
                break
            head = os.path.basename(tokens[0])
        if not tokens:
            continue
        second = tokens[1] if len(tokens) > 1 else ""

        if head in _PLAN_BLOCKED_COMMANDS:
            return f"plan mode blocks mutating command: {head}"
        if head.startswith("mkfs"):
            return "plan mode blocks filesystem formatting"
        if head in _PLAN_SHELL_WRAPPERS and any(
            t == "-c" or (t.startswith("-") and "c" in t[1:] and not t.startswith("--"))
            for t in tokens[1:]
        ):
            return f"plan mode blocks shell subcommand: {head} -c"
        if head == "xargs":
            return "plan mode blocks xargs execution"
        if head == "find" and any(
            t in {"-delete", "-exec", "-execdir", "-ok", "-okdir"} for t in tokens[1:]
        ):
            return "plan mode blocks mutating find action"
        if head in {"pip", "pip3"} and second == "install":
            return "plan mode blocks dependency installation"
        if head == "npm" and second == "install":
            return "plan mode blocks dependency installation"
        if head == "cargo" and second == "install":
            return "plan mode blocks dependency installation"
        if head == "git" and second in _PLAN_BLOCKED_GIT:
            return f"plan mode blocks mutating git command: git {second}"
        if head == "sed" and any(
            token == "--in-place" or token.startswith("-i") for token in tokens[1:]
        ):
            return "plan mode blocks in-place file edits"
        if head.startswith("python") and (
            any(t == "-c" or t.startswith("-c") for t in tokens[1:]) or "<<" in segment
        ) and _PYTHON_WRITE_HINTS.search(segment):
            return "plan mode blocks python file writes"

    scrubbed = _strip_harmless_redirects(command)
    if ">" in scrubbed:
        return "plan mode blocks shell output redirection"
    return None


def _scrubbed_env() -> dict[str, str]:
    """Return the process environment without credential-bearing variables."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_MARKERS):
            continue
        env[key] = value
    return env


def _clamp(value: Any, default: int, *, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _bool_flag(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return None


def _cap_text(text: str, limit: int = MAX_COMMAND_OUTPUT) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit], True


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------


def _tool_schema(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def _read_file_schema() -> dict[str, Any]:
    return _tool_schema(
        "read_file",
        "Read a UTF-8 text file inside the workspace with a bounded line window.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path."},
                "start_line": {
                    "type": "integer",
                    "description": "First line to read (1-based, default 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Last line to read (default 160, capped at 200 lines).",
                },
            },
            "required": ["path"],
        },
    )


def _list_dir_schema() -> dict[str, Any]:
    return _tool_schema(
        "list_dir",
        "List a workspace directory, skipping build and VCS directories.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path (default '.')."},
                "max_entries": {
                    "type": "integer",
                    "description": "Maximum entries to return (default 100).",
                },
            },
            "required": [],
        },
    )


def _glob_files_schema() -> dict[str, Any]:
    return _tool_schema(
        "glob_files",
        "Find files under a workspace directory with a glob pattern.",
        {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py'."},
                "path": {"type": "string", "description": "Search root (default '.')."},
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matches to return (default 60).",
                },
            },
            "required": ["pattern"],
        },
    )


def _grep_search_schema() -> dict[str, Any]:
    return _tool_schema(
        "grep_search",
        "Search text files with ripgrep when available, with a Python fallback.",
        {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression to search for."},
                "path": {"type": "string", "description": "File or directory (default '.')."},
                "max_matches": {
                    "type": "integer",
                    "description": "Maximum matches to return (default 40).",
                },
            },
            "required": ["pattern"],
        },
    )


def _write_file_schema() -> dict[str, Any]:
    return _tool_schema(
        "write_file",
        "Atomically create or overwrite a UTF-8 text file inside the workspace.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path."},
                "content": {"type": "string", "description": "Complete file contents."},
            },
            "required": ["path", "content"],
        },
    )


def _edit_file_schema() -> dict[str, Any]:
    return _tool_schema(
        "edit_file",
        "Replace exact text occurrences in a workspace file atomically.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path."},
                "search": {"type": "string", "description": "Exact text to replace."},
                "replace": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "search", "replace"],
        },
    )


def _run_command_schema(agent_mode: str) -> dict[str, Any]:
    description = "Run a shell command in the workspace."
    if agent_mode == "plan":
        description = (
            "Run a read-only shell command in the workspace. Mutating and "
            "destructive commands are blocked in plan mode."
        )
    return _tool_schema(
        "run_command",
        description,
        {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "timeout_s": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 30, max 120).",
                },
            },
            "required": ["command"],
        },
    )


def _load_skill_schema() -> dict[str, Any]:
    return _tool_schema(
        "load_skill",
        "Load the full body of a workspace skill by name.",
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill name to load."},
            },
            "required": ["name"],
        },
    )


def get_tool_schemas(*, agent_mode: str = "build", include_skills: bool = True) -> list[dict]:
    """Return OpenAI-compatible tool definitions for the active agent mode."""
    mode = normalize_agent_mode(agent_mode)
    schemas: list[dict[str, Any]] = [
        _read_file_schema(),
        _list_dir_schema(),
        _glob_files_schema(),
        _grep_search_schema(),
    ]
    if mode == "build":
        schemas.extend([_write_file_schema(), _edit_file_schema()])
    schemas.append(_run_command_schema(mode))
    if include_skills:
        schemas.append(_load_skill_schema())
    if mode == "build":
        schemas.append(json.loads(json.dumps(SEND_FILE_TOOL_SCHEMA)))
    return schemas


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------


def tool_read_file(
    workspace: Path, *, path: str, start_line: int = 1, end_line: int = 160
) -> dict[str, Any]:
    """Read a bounded, line-numbered window of a workspace text file."""
    root = _workspace_root(workspace)
    resolved, error = _resolve_workspace_path(workspace, path)
    if error or resolved is None:
        return {"ok": False, "error": error or "invalid path"}
    rel = _relative_posix(root, resolved)
    refusal = _is_secret_or_locked(rel, resolved, for_write=False)
    if refusal:
        return {"ok": False, "error": refusal}
    if not resolved.is_file():
        return {"ok": False, "error": f"not a file: {rel}"}

    try:
        with resolved.open("rb") as handle:
            if b"\x00" in handle.read(4096):
                return {"ok": False, "error": f"binary file rejected: {rel}"}
        text = resolved.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "error": f"cannot read {rel}: {exc}"}

    lines = text.splitlines()
    total = len(lines)
    start = _clamp(start_line, 1, low=1, high=max(total, 1))
    end = _clamp(end_line, 160, low=start, high=max(total, start))
    end = min(end, start + MAX_READ_LINES - 1)

    chunks: list[str] = []
    used = 0
    last = start - 1
    truncated = False
    for index in range(start, min(end, total) + 1):
        row = f"{index}: {lines[index - 1]}"
        if used + len(row) + 1 > MAX_READ_CHARS:
            truncated = True
            break
        chunks.append(row)
        used += len(row) + 1
        last = index
    if last < total:
        truncated = True
    if not chunks and total > 0 and start <= total:
        truncated = True

    return {
        "ok": True,
        "path": rel,
        "start_line": start,
        "end_line": last,
        "total_lines": total,
        "truncated": truncated,
        "content": "\n".join(chunks),
    }


def tool_list_dir(
    workspace: Path, *, path: str = ".", max_entries: int = 100
) -> dict[str, Any]:
    """List a workspace directory, directories first and build dirs skipped."""
    root = _workspace_root(workspace)
    resolved, error = _resolve_workspace_path(workspace, path)
    if error or resolved is None:
        return {"ok": False, "error": error or "invalid path"}
    rel = _relative_posix(root, resolved)
    refusal = _is_secret_or_locked(rel, resolved, for_write=False)
    if refusal:
        return {"ok": False, "error": refusal}
    if not resolved.is_dir():
        return {"ok": False, "error": f"not a directory: {rel}"}

    limit = _clamp(max_entries, 100, low=1, high=1000)
    dirs: list[str] = []
    files: list[str] = []
    try:
        with os.scandir(resolved) as entries:
            for entry in entries:
                name = entry.name
                try:
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    is_dir = False
                if is_dir:
                    if name in IGNORED_DIRS:
                        continue
                    dirs.append(name + "/")
                else:
                    files.append(name)
    except OSError as exc:
        return {"ok": False, "error": f"cannot list {rel}: {exc}"}

    ordered = sorted(dirs, key=str.lower) + sorted(files, key=str.lower)
    truncated = len(ordered) > limit
    return {
        "ok": True,
        "path": rel,
        "entries": ordered[:limit],
        "truncated": truncated,
    }


def tool_glob_files(
    workspace: Path, *, pattern: str, path: str = ".", max_results: int = 60
) -> dict[str, Any]:
    """Return sorted workspace-relative file paths matching a glob pattern."""
    root = _workspace_root(workspace)
    resolved, error = _resolve_workspace_path(workspace, path)
    if error or resolved is None:
        return {"ok": False, "error": error or "invalid path"}
    base_rel = _relative_posix(root, resolved)
    refusal = _is_secret_or_locked(base_rel, resolved, for_write=False)
    if refusal:
        return {"ok": False, "error": refusal}
    if not resolved.is_dir():
        return {"ok": False, "error": f"not a directory: {base_rel}"}
    if not isinstance(pattern, str) or not pattern.strip():
        return {"ok": False, "error": "pattern is required"}
    if "\x00" in pattern:
        return {"ok": False, "error": "pattern contains a NUL byte"}
    pattern_parts = Path(pattern).parts
    if Path(pattern).is_absolute() or ".." in pattern_parts:
        return {"ok": False, "error": "pattern must stay inside the workspace"}

    limit = _clamp(max_results, 60, low=1, high=MAX_GLOB_RESULTS)
    try:
        candidates = (
            resolved.glob(pattern) if "**" in pattern else resolved.rglob(pattern)
        )
        found: list[str] = []
        for candidate in candidates:
            try:
                candidate_resolved = candidate.resolve()
            except OSError:
                continue
            if not candidate_resolved.is_relative_to(root):
                continue
            if not candidate_resolved.is_file():
                continue
            rel = _relative_posix(root, candidate_resolved)
            parts = rel.split("/")
            if any(part in IGNORED_DIRS for part in parts[:-1]):
                continue
            if _is_secret_or_locked(rel, candidate_resolved, for_write=False):
                continue
            found.append(rel)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"invalid glob: {exc}"}

    ordered = sorted(set(found), key=str.lower)
    return {
        "ok": True,
        "pattern": pattern,
        "path": base_rel,
        "files": ordered[:limit],
        "truncated": len(ordered) > limit,
    }


def _grep_python(
    root: Path, resolved: Path, regex: re.Pattern[str], limit: int
) -> tuple[list[str], bool]:
    matches: list[str] = []
    truncated = False
    used = 0

    if resolved.is_file():
        targets = [resolved]
    else:
        targets = sorted(
            (p for p in resolved.rglob("*") if p.is_file()),
            key=lambda item: str(item).lower(),
        )

    for target in targets:
        try:
            resolved_target = target.resolve()
        except OSError:
            continue
        if not resolved_target.is_relative_to(root) or not resolved_target.is_file():
            continue
        rel_parts = resolved_target.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts[:-1]):
            continue
        rel = _relative_posix(root, resolved_target)
        if _is_secret_or_locked(rel, resolved_target, for_write=False):
            continue
        try:
            if resolved_target.stat().st_size > MAX_GREP_FILE_BYTES:
                continue
            data = resolved_target.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:4096]:
            continue
        try:
            text = data.decode("utf-8", errors="replace")
        except Exception:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not regex.search(line):
                continue
            row = f"{rel}:{lineno}:{line}"
            if used + len(row) + 1 > MAX_COMMAND_OUTPUT:
                return matches, True
            matches.append(row)
            used += len(row) + 1
            if len(matches) >= limit:
                return matches, True
    return matches, truncated


def tool_grep_search(
    workspace: Path, *, pattern: str, path: str = ".", max_matches: int = 40
) -> dict[str, Any]:
    """Search workspace files with ripgrep when available, else Python regex."""
    root = _workspace_root(workspace)
    resolved, error = _resolve_workspace_path(workspace, path)
    if error or resolved is None:
        return {"ok": False, "error": error or "invalid path"}
    rel = _relative_posix(root, resolved)
    refusal = _is_secret_or_locked(rel, resolved, for_write=False)
    if refusal:
        return {"ok": False, "error": refusal}
    if not isinstance(pattern, str) or not pattern.strip():
        return {"ok": False, "error": "pattern is required"}
    if "\x00" in pattern:
        return {"ok": False, "error": "pattern contains a NUL byte"}

    limit = _clamp(max_matches, 40, low=1, high=MAX_GREP_MATCHES)
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return {"ok": False, "error": f"invalid regex: {exc}"}

    matches: list[str] = []
    truncated = False
    rg = shutil.which("rg")
    if rg:
        cmd = [
            rg,
            "-n",
            "-H",
            "--no-heading",
            "--color",
            "never",
            "-m",
            str(limit),
            "--max-filesize",
            "200K",
            "--",
            pattern,
            str(resolved),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=root,
                env=_scrubbed_env(),
                capture_output=True,
                text=True,
                timeout=20,
            )
            output = (proc.stdout or "").strip()
            if proc.returncode in (0, 1):
                used = 0
                for row in output.splitlines():
                    prefix = row.split(":", 1)[0]
                    candidate = Path(prefix)
                    if candidate.is_absolute():
                        try:
                            candidate_rel = candidate.resolve().relative_to(root).as_posix()
                        except (OSError, ValueError):
                            continue
                    else:
                        candidate_rel = prefix.replace("\\", "/")
                        if candidate_rel.startswith("./"):
                            candidate_rel = candidate_rel[2:]
                    parts = candidate_rel.split("/")
                    if any(part in IGNORED_DIRS for part in parts[:-1]):
                        continue
                    if _is_secret_or_locked(
                        candidate_rel, root / candidate_rel, for_write=False
                    ):
                        continue
                    if used + len(row) + 1 > MAX_COMMAND_OUTPUT:
                        truncated = True
                        break
                    matches.append(row)
                    used += len(row) + 1
                    if len(matches) >= limit:
                        truncated = True
                        break
            else:
                matches, truncated = _grep_python(root, resolved, regex, limit)
        except (OSError, subprocess.SubprocessError):
            matches, truncated = _grep_python(root, resolved, regex, limit)
    else:
        matches, truncated = _grep_python(root, resolved, regex, limit)

    return {
        "ok": True,
        "pattern": pattern,
        "path": rel,
        "matches": matches,
        "truncated": truncated,
    }


def _atomic_write(resolved: Path, content: str) -> None:
    data = content.encode("utf-8")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.", suffix=".tmp", dir=resolved.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, resolved)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def tool_write_file(workspace: Path, *, path: str, content: str) -> dict[str, Any]:
    """Atomically write a UTF-8 text file (<= 512 KiB) inside the workspace."""
    root = _workspace_root(workspace)
    resolved, error = _resolve_workspace_path(workspace, path, allow_missing=True)
    if error or resolved is None:
        return {"ok": False, "error": error or "invalid path"}
    if not isinstance(content, str):
        return {"ok": False, "error": "content must be a string"}
    rel = _relative_posix(root, resolved)
    refusal = _is_secret_or_locked(rel, resolved, for_write=True)
    if refusal:
        return {"ok": False, "error": refusal}
    if resolved.exists() and resolved.is_dir():
        return {"ok": False, "error": f"path is a directory: {rel}"}

    data = content.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        return {
            "ok": False,
            "error": f"content exceeds {MAX_WRITE_BYTES} byte limit ({len(data)} bytes)",
        }
    try:
        _atomic_write(resolved, content)
    except OSError as exc:
        return {"ok": False, "error": f"cannot write {rel}: {exc}"}
    return {"ok": True, "path": rel, "bytes": len(data)}


def tool_edit_file(
    workspace: Path, *, path: str, search: str, replace: str
) -> dict[str, Any]:
    """Replace every exact occurrence of ``search`` in a workspace file."""
    root = _workspace_root(workspace)
    resolved, error = _resolve_workspace_path(workspace, path)
    if error or resolved is None:
        return {"ok": False, "error": error or "invalid path"}
    rel = _relative_posix(root, resolved)
    refusal = _is_secret_or_locked(rel, resolved, for_write=True)
    if refusal:
        return {"ok": False, "error": refusal}
    if not isinstance(search, str) or not search:
        return {"ok": False, "error": "search text is required"}
    if not isinstance(replace, str):
        return {"ok": False, "error": "replace text must be a string"}
    if not resolved.is_file():
        return {"ok": False, "error": f"not a file: {rel}"}

    try:
        with resolved.open("rb") as handle:
            if b"\x00" in handle.read(4096):
                return {"ok": False, "error": f"binary file rejected: {rel}"}
        text = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"cannot read {rel}: {exc}"}

    count = text.count(search)
    if count == 0:
        return {"ok": False, "error": f"search text not found in {rel}"}

    updated = text.replace(search, replace)
    data = updated.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        return {
            "ok": False,
            "error": f"result exceeds {MAX_WRITE_BYTES} byte limit ({len(data)} bytes)",
        }
    try:
        _atomic_write(resolved, updated)
    except OSError as exc:
        return {"ok": False, "error": f"cannot write {rel}: {exc}"}
    return {
        "ok": True,
        "path": rel,
        "replacements": count,
        "bytes": len(data),
    }


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def tool_run_command(
    workspace: Path,
    *,
    command: str,
    timeout_s: int = DEFAULT_COMMAND_TIMEOUT,
    agent_mode: str = "build",
) -> dict[str, Any]:
    """Run a shell command in the workspace with a hard timeout and scrubbed env."""
    mode = normalize_agent_mode(agent_mode)
    if not isinstance(command, str) or not command.strip():
        return {"ok": False, "error": "command is required"}
    if mode == "plan":
        blocked = _is_plan_command_blocked(command)
        if blocked:
            return {"ok": False, "error": blocked}

    root = _workspace_root(workspace)
    if not root.is_dir():
        return {"ok": False, "error": f"workspace is not a directory: {root}"}
    timeout = min(120, max(1, _clamp(timeout_s, DEFAULT_COMMAND_TIMEOUT, low=1, high=120)))

    timed_out = False
    stdout = ""
    stderr = ""
    exit_code = -1
    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
            cwd=root,
            env=_scrubbed_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        return {"ok": False, "error": f"cannot start command: {exc}"}

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
    except BaseException:
        _kill_process_group(proc)
        raise

    exit_code = proc.returncode if proc.returncode is not None else -9
    stdout, out_cut = _cap_text(stdout or "")
    stderr, err_cut = _cap_text(stderr or "")
    return {
        "ok": exit_code == 0 and not timed_out,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "stdout": stdout,
        "stderr": stderr,
        "output_truncated": out_cut or err_cut,
    }


def tool_load_skill(harness_tree: Any, *, name: str) -> dict[str, Any]:
    """Load a skill body from a harness tree (lazily building the default tree)."""
    skill_name = str(name or "").strip()
    if not skill_name:
        return {"ok": False, "error": "skill name is required"}

    tree = harness_tree
    if tree is None:
        try:
            from nexus.harness import load_harness_tree
        except Exception as exc:  # pragma: no cover - depends on optional module
            return {"ok": False, "error": f"harness tree unavailable: {exc}"}
        try:
            tree = load_harness_tree()
        except Exception as exc:
            return {"ok": False, "error": f"cannot load harness tree: {exc}"}

    loader = getattr(tree, "load_skill_body", None)
    try:
        if callable(loader):
            body = loader(skill_name)
        else:
            from nexus.harness import load_skill_body

            body = load_skill_body(tree, skill_name)
    except KeyError:
        body = ""
    except Exception as exc:
        return {"ok": False, "error": f"cannot load skill {skill_name!r}: {exc}"}
    if not body:
        available = getattr(tree, "skill_names", None)
        if callable(available):
            try:
                available = available()
            except Exception:
                available = None
        if not available:
            skills = getattr(tree, "skills", None)
            if isinstance(skills, dict):
                available = sorted(skills)
        hint = f" (available: {', '.join(map(str, available))})" if available else ""
        return {"ok": False, "error": f"unknown skill: {skill_name}{hint}"}
    return {"ok": True, "name": skill_name, "content": body}


def tool_send_file(
    *,
    filename: str,
    content: str,
    executable: Optional[bool] = None,
    drop_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Deliver a generated file into the sandboxed Nexus drop folder."""
    try:
        result = write_drop_file(
            filename,
            content,
            executable=_bool_flag(executable),
            drop_dir=drop_dir,
        )
    except (ValueError, OSError, TypeError) as exc:
        return {"ok": False, "error": str(exc)}
    return result


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------


def _parse_arguments(raw: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            return None, f"invalid JSON arguments: {exc}"
        if parsed is None:
            return {}, None
        if not isinstance(parsed, dict):
            return None, "tool arguments must be a JSON object"
        return parsed, None
    return None, "tool arguments must be a dict or JSON object string"


def _run_harness_hooks(
    harness_tree: Any, event: str, payload: dict[str, Any], workspace: Path
) -> Any:
    try:
        from nexus.harness import run_hooks
    except Exception:
        return None
    try:
        return run_hooks(harness_tree, event, payload, workspace=workspace)
    except Exception:
        return None


def _arg_int(args: dict[str, Any], key: str, default: int) -> int:
    try:
        return int(args.get(key, default))
    except (TypeError, ValueError):
        return default


def _count_lines(value: object) -> int:
    text = str(value or "")
    return len(text.splitlines())


def _summarize(name: str, args: dict[str, Any], result: dict[str, Any]) -> str:
    if not result.get("ok"):
        return f"{name} · error: {str(result.get('error', 'failed'))[:80]}"
    if name == "read_file":
        return (
            f"read_file  {result.get('path')} "
            f"(L{result.get('start_line')}-{result.get('end_line')})"
        )
    if name == "list_dir":
        return f"list_dir · {result.get('path')} ({len(result.get('entries', []))} entries)"
    if name == "glob_files":
        return f"glob_files  {result.get('pattern')} -> {len(result.get('files', []))} files"
    if name == "grep_search":
        return (
            f"grep_search  /{result.get('pattern')}/ "
            f"-> {len(result.get('matches', []))} matches"
        )
    if name == "write_file":
        lines = _count_lines(args.get("content"))
        return (
            f"write_file  {result.get('path')} "
            f"({lines} lines, {result.get('bytes', 0)} B)"
        )
    if name == "edit_file":
        added = _count_lines(args.get("replace"))
        removed = _count_lines(args.get("search"))
        return (
            f"edit_file  {result.get('path')} "
            f"(+{added}/-{removed}, {result.get('replacements', 0)}x)"
        )
    if name == "run_command":
        command = str(args.get("command", "")).strip()
        timeout_note = " (timeout)" if result.get("timed_out") else ""
        return f"run_command  $ {command[:110]} -> exit {result.get('exit_code')}{timeout_note}"
    if name == "send_file":
        relative = result.get("relative") or result.get("path")
        return f"send_file · {relative} ({result.get('bytes', 0)} B)"
    if name == "load_skill":
        return f"load_skill · {result.get('name')}"
    return name


def execute_tool_call(
    tc: dict,
    *,
    workspace: Path,
    agent_mode: str = "build",
    drop_dir: Optional[Path] = None,
    harness_tree: Optional[Any] = None,
    airlock: Optional[Any] = None,
    span_id: str = "",
) -> tuple[dict, str]:
    """Execute one tool call, returning ``(result, compact_summary)``."""
    if not isinstance(tc, dict):
        return {"ok": False, "error": "tool call must be a dict"}, "tool call · invalid"

    call = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(call.get("name") or "").strip()
    args, arg_error = _parse_arguments(call.get("arguments"))
    if arg_error or args is None:
        return {"ok": False, "error": arg_error or "invalid arguments"}, (
            f"{name or 'tool'} · invalid arguments"
        )
    if not name:
        return {"ok": False, "error": "tool name is required"}, "tool · missing name"

    try:
        mode = normalize_agent_mode(agent_mode)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, f"{name} -> blocked: bad mode"

    if mode == "plan" and name in WRITE_TOOLS:
        return (
            {"ok": False, "error": f"tool '{name}' is not available in plan mode"},
            f"{name} -> blocked: plan mode",
        )

    known = (READ_ONLY_TOOLS | WRITE_TOOLS | {"run_command"})
    if name not in known:
        return (
            {"ok": False, "error": f"unknown tool: {name}"},
            f"{name} · unknown tool",
        )

    root = _workspace_root(workspace)
    raw_target = str(args.get("path") or args.get("filename") or "")
    target_path = raw_target
    if not target_path and name in {"list_dir", "glob_files", "grep_search"}:
        target_path = "."
    elif raw_target and name != "send_file":
        resolved_t, _err_t = _resolve_workspace_path(root, raw_target)
        if resolved_t is not None:
            target_path = _relative_posix(root, resolved_t)
    if airlock is not None and span_id:
        if airlock.is_quarantined(span_id):
            return (
                {"ok": False, "error": f"Blocked by Airlock: span '{span_id}' is quarantined"},
                f"{name} -> quarantined",
            )
        ok_perm, perm_reason = airlock.check_permission(span_id, name, target_path)
        if not ok_perm:
            airlock.quarantine_on_alert(span_id, perm_reason)
            return (
                {"ok": False, "error": f"Blocked by Airlock: {perm_reason}"},
                f"{name} -> blocked: airlock",
            )

    hooks_active = harness_tree is not None and bool(getattr(harness_tree, "hooks", None))
    if hooks_active:
        outcome = _run_harness_hooks(
            harness_tree,
            "PreToolUse",
            {"tool": name, "arguments": args, "agent_mode": mode},
            root,
        )
        if outcome is not None and not bool(getattr(outcome, "allowed", True)):
            reason = str(getattr(outcome, "reason", "") or "denied")
            return (
                {"ok": False, "error": f"Blocked by PreToolUse hook: {reason}"},
                f"{name} -> blocked: {reason}",
            )

    if name == "read_file":
        result = tool_read_file(
            root,
            path=str(args.get("path", "")),
            start_line=_arg_int(args, "start_line", 1),
            end_line=_arg_int(args, "end_line", 160),
        )
    elif name == "list_dir":
        result = tool_list_dir(
            root,
            path=str(args.get("path", ".") or "."),
            max_entries=_arg_int(args, "max_entries", 100),
        )
    elif name == "glob_files":
        result = tool_glob_files(
            root,
            pattern=str(args.get("pattern", "")),
            path=str(args.get("path", ".") or "."),
            max_results=_arg_int(args, "max_results", 60),
        )
    elif name == "grep_search":
        result = tool_grep_search(
            root,
            pattern=str(args.get("pattern", "")),
            path=str(args.get("path", ".") or "."),
            max_matches=_arg_int(args, "max_matches", 40),
        )
    elif name == "write_file":
        result = tool_write_file(
            root,
            path=str(args.get("path", "")),
            content=args.get("content", ""),
        )
    elif name == "edit_file":
        result = tool_edit_file(
            root,
            path=str(args.get("path", "")),
            search=args.get("search", ""),
            replace=args.get("replace", ""),
        )
    elif name == "run_command":
        result = tool_run_command(
            root,
            command=str(args.get("command", "")),
            timeout_s=_arg_int(args, "timeout_s", DEFAULT_COMMAND_TIMEOUT),
            agent_mode=mode,
        )
    elif name == "load_skill":
        result = tool_load_skill(harness_tree, name=str(args.get("name", "")))
    else:  # send_file
        result = tool_send_file(
            filename=str(args.get("filename", "")),
            content=args.get("content", ""),
            executable=args.get("executable"),
            drop_dir=drop_dir,
        )

    if not isinstance(result, dict):
        result = {"ok": False, "error": "tool returned a non-dict result"}
    summary = _summarize(name, args, result)

    if airlock is not None and span_id:
        if result.get("ok"):
            if name in READ_ONLY_TOOLS and target_path:
                airlock.record_read(span_id, target_path)
            elif name in WRITE_TOOLS and target_path:
                airlock.record_write(span_id, target_path)
        else:
            err_msg = str(result.get("error") or "").lower()
            if any(k in err_msg for k in ("locked", "secret", "outside workspace", "protected", "blocked")):
                airlock.quarantine_on_alert(span_id, str(result.get("error") or "security error"))

    if hooks_active:
        _run_harness_hooks(
            harness_tree,
            "PostToolUse",
            {"tool": name, "arguments": args, "agent_mode": mode, "result": result},
            root,
        )
    return result, summary
