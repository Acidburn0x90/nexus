"""Canonical 8-component harness tree: prompt, guardrails, tools, memory,
hooks, skills, scripts, subagents.

The tree is layered.  A higher layer overrides a lower one by name, with two
deliberate exceptions that protect invariants:

* ``<workspace>/.nexus/memory.md`` *appends* to the inherited memory, so
  project conventions never erase the standing engineering rules.
* ``overlay_dir`` never contributes hooks.  Automated Harness^2 probes write
  into the overlay layer with model-generated content, so that layer must not
  be able to inject shell commands.

Every path read from a layer is resolved and checked against that layer root.
A symlink that points outside its layer is rejected instead of followed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tempfile
from typing import Optional

from nexus.visualizer import render_panel

HARNESS_COMPONENTS: tuple[str, ...] = (
    "system_prompt",
    "guardrails",
    "tool_guidance",
    "memory",
    "hooks",
    "skills",
    "scripts",
    "subagents",
)

HOOK_EVENTS: tuple[str, ...] = (
    "PreToolUse",
    "PostToolUse",
    "UserPromptSubmit",
    "Stop",
)

BUILTIN_HARNESS_DIR = Path(__file__).resolve().parent.parent / "config" / "harness"
USER_HARNESS_DIR = Path.home() / ".config" / "nexus" / "harness"
USER_SKILLS_DIR = Path.home() / ".config" / "nexus" / "skills"

MARKDOWN_COMPONENTS: tuple[str, ...] = ("system_prompt", "guardrails", "tool_guidance", "memory")

_MEMORY_APPEND_HEADER = "## Workspace conventions (.nexus/memory.md)"
_SECRET_MARKERS: tuple[str, ...] = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH")
_CONTEXT_LIMIT = 2500
_DOC_BUDGETS = {"guardrails": 650, "tool_guidance": 750, "memory": 450}
_SKILL_LINE_WIDTH = 70


@dataclass
class SkillSpec:
    """A lazily loaded skill: metadata up front, body on ``load_skill``."""

    name: str
    description: str
    path: Path


@dataclass
class HookOutcome:
    """Result of running the hooks for one event."""

    allowed: bool
    reason: str = ""
    output: str = ""


@dataclass
class HarnessTree:
    """Fully merged, precedence-resolved view of a harness tree."""

    system_prompt: str
    guardrails: str
    tool_guidance: str
    memory: str
    hooks: dict[str, list[dict]]
    skills: dict[str, SkillSpec]
    scripts: dict[str, Path]
    subagents: dict[str, dict]
    sources: list[str]


# ---------------------------------------------------------------------------
# Path and file helpers
# ---------------------------------------------------------------------------


def _assert_within(root: Path, candidate: Path) -> Path:
    """Resolve ``candidate`` and refuse it when it escapes ``root``."""
    root_resolved = Path(root).resolve()
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Refusing symlink that escapes harness layer: {candidate} -> {resolved}"
        ) from exc
    return resolved


def _layer_file(root: Path, relative: str) -> Optional[Path]:
    """Return the regular file ``root/relative`` or ``None``; reject escapes."""
    candidate = Path(root) / relative
    if not candidate.is_symlink() and not candidate.exists():
        return None
    resolved = _assert_within(root, candidate)
    if not resolved.is_file():
        return None
    return resolved


def _layer_dir(root: Path, relative: str) -> Optional[Path]:
    """Return the directory ``root/relative`` or ``None``; reject escapes."""
    candidate = Path(root) / relative
    if not candidate.is_symlink() and not candidate.exists():
        return None
    resolved = _assert_within(root, candidate)
    if not resolved.is_dir():
        return None
    return resolved


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - unreadable file is a config bug
        raise ValueError(f"Cannot read harness file {path}: {exc}") from exc


def _scaffold_hook_map() -> dict[str, list[dict]]:
    return {event: [] for event in HOOK_EVENTS}


def _clip(text: str, limit: int) -> str:
    """Keep whole leading lines of ``text`` within ``limit`` characters."""
    text = text.strip()
    if len(text) <= limit:
        return text
    kept: list[str] = []
    used = 0
    for line in text.splitlines():
        if used + len(line) + 1 > limit - 2:
            break
        kept.append(line)
        used += len(line) + 1
    if not kept:
        return text[:limit].rstrip()
    return "\n".join(kept) + "\n…"


def _one_line(text: str, width: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= width:
        return flat
    return flat[: max(0, width - 1)].rstrip() + "…"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_skill_frontmatter(text: str, fallback_name: str = "") -> tuple[str, str, str]:
    """Parse ``---`` YAML frontmatter without PyYAML.

    Returns ``(name, description, body)``.  Missing keys fall back to
    ``fallback_name`` and ``""``; a document without frontmatter is returned
    verbatim as the body.
    """
    document = text.lstrip("\ufeff")
    name = fallback_name
    description = ""
    lines = document.split("\n")
    if not lines or lines[0].strip() != "---":
        return name, description, document

    end = None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            end = index
            break
    if end is None:
        return name, description, document

    for raw in lines[1:end]:
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key == "name" and value:
            name = value
        elif key == "description":
            description = value
    body = "\n".join(lines[end + 1 :]).lstrip("\n")
    return name, description, body


def load_harness_tree(
    workspace: Optional[Path] = None,
    *,
    overlay_dir: Optional[Path] = None,
    user_dir: Optional[Path] = None,
    builtin_dir: Optional[Path] = None,
) -> HarnessTree:
    """Merge the harness layers in precedence order.

    Layers: builtin -> user -> ``<workspace>/.nexus`` -> ``overlay_dir``.
    The overlay never contributes hooks.
    """
    layers: list[tuple[str, Path]] = []
    builtin = Path(builtin_dir) if builtin_dir is not None else BUILTIN_HARNESS_DIR
    if builtin.is_dir():
        layers.append(("builtin", builtin))

    explicit_user = user_dir is not None
    if explicit_user:
        effective_user: Optional[Path] = Path(user_dir)  # type: ignore[arg-type]
    else:
        effective_user = USER_HARNESS_DIR if USER_HARNESS_DIR.is_dir() else None
    if effective_user is not None and effective_user.is_dir():
        layers.append(("user", effective_user))

    if workspace is not None:
        nexus_dir = Path(workspace) / ".nexus"
        if nexus_dir.is_dir():
            layers.append(("workspace", nexus_dir))

    if overlay_dir is not None and Path(overlay_dir).is_dir():
        layers.append(("overlay", Path(overlay_dir)))

    sources = [f"{kind}={root}" for kind, root in layers]

    # Markdown components -------------------------------------------------
    docs: dict[str, str] = {name: "" for name in MARKDOWN_COMPONENTS}
    memory_base = ""
    memory_appends: list[str] = []
    for kind, root in layers:
        for component in MARKDOWN_COMPONENTS:
            path = _layer_file(root, f"{component}.md")
            if path is None:
                continue
            body = _read_text(path).strip()
            if not body:
                continue
            if component == "memory":
                if kind == "workspace":
                    memory_appends.append(body)
                else:
                    memory_base = body
                    memory_appends = []
            else:
                docs[component] = body

    memory = memory_base
    if memory_appends:
        block = _MEMORY_APPEND_HEADER + "\n\n" + "\n\n".join(memory_appends)
        memory = f"{memory_base}\n\n{block}".strip() if memory_base else block

    # Hooks ---------------------------------------------------------------
    hooks = _scaffold_hook_map()
    for kind, root in layers:
        if kind == "overlay":
            continue
        path = _layer_file(root, "hooks.json")
        if path is None:
            continue
        try:
            data = json.loads(_read_text(path))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid hooks.json at {path}: {exc}") from exc
        raw = data.get("hooks") if isinstance(data, dict) else None
        if not isinstance(raw, dict):
            raise ValueError(f"hooks.json at {path} must contain a 'hooks' object")
        for event, entries in raw.items():
            if event not in HOOK_EVENTS:
                raise ValueError(f"Unknown hook event '{event}' in {path}")
            if not isinstance(entries, list):
                raise ValueError(f"Hook event '{event}' in {path} must be a list")
            hooks[event].extend(entry for entry in entries if isinstance(entry, dict))

    # Skills --------------------------------------------------------------
    skills: dict[str, SkillSpec] = {}
    skill_roots: list[Path] = []
    shared_user_skills = USER_SKILLS_DIR if USER_SKILLS_DIR.is_dir() else None
    for kind, root in layers:
        # Shared user skills have user-level precedence even with explicit test dirs.
        if kind in {"workspace", "overlay"} and shared_user_skills is not None:
            skill_roots.append(shared_user_skills)
            shared_user_skills = None
        skills_dir = _layer_dir(root, "skills")
        if skills_dir is not None:
            skill_roots.append(skills_dir)
    if shared_user_skills is not None:
        skill_roots.append(shared_user_skills)

    for skills_dir in skill_roots:
        for entry in sorted(skills_dir.iterdir()):
            if entry.is_symlink():
                _assert_within(skills_dir, entry)
            if entry.is_dir():
                path = _layer_file(skills_dir, f"{entry.name}/SKILL.md")
                fallback = entry.name
            elif entry.is_file() and entry.suffix.lower() == ".md":
                path = _layer_file(skills_dir, entry.name)
                fallback = entry.stem
            else:
                continue
            if path is None:
                continue
            name, description, _body = parse_skill_frontmatter(
                _read_text(path), fallback_name=fallback
            )
            if not name:
                continue
            skills[name] = SkillSpec(name=name, description=description, path=path)

    # Scripts -------------------------------------------------------------
    scripts: dict[str, Path] = {}
    for _kind, root in layers:
        scripts_dir = _layer_dir(root, "scripts")
        if scripts_dir is None:
            continue
        for entry in sorted(scripts_dir.iterdir()):
            path = _layer_file(scripts_dir, entry.name)
            if path is None:
                continue
            scripts[path.name] = path

    # Subagents -----------------------------------------------------------
    subagents: dict[str, dict] = {}
    for _kind, root in layers:
        agents_dir = _layer_dir(root, "subagents")
        if agents_dir is None:
            continue
        for entry in sorted(agents_dir.iterdir()):
            if entry.suffix != ".json":
                continue
            path = _layer_file(agents_dir, entry.name)
            if path is None:
                continue
            try:
                data = json.loads(_read_text(path))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid subagent spec at {path}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"Subagent spec at {path} must be a JSON object")
            name = str(data.get("name") or entry.stem)
            subagents[name] = data

    return HarnessTree(
        system_prompt=docs["system_prompt"],
        guardrails=docs["guardrails"],
        tool_guidance=docs["tool_guidance"],
        memory=memory,
        hooks=hooks,
        skills=skills,
        scripts=scripts,
        subagents=subagents,
        sources=sources,
    )


def load_skill_body(tree: HarnessTree, name: str) -> str:
    """Return the full text of a registered skill."""
    spec = tree.skills.get(name)
    if spec is None:
        raise KeyError(f"Unknown skill '{name}'")
    return _read_text(spec.path)


def discover_workspace_context(
    workspace: Optional[Path], *, max_chars: int = 4000
) -> str:
    """Return a bounded snippet of ``NEXUS.md`` or ``AGENTS.md``.

    Only regular files are trusted.  A symlink that resolves outside the
    workspace raises ``ValueError``; an in-workspace symlink is skipped.
    """
    if workspace is None or max_chars <= 0:
        return ""
    ws = Path(workspace)
    if not ws.is_dir():
        return ""
    ws_resolved = ws.resolve()

    for filename in ("NEXUS.md", "AGENTS.md"):
        candidate = ws / filename
        if candidate.is_symlink():
            _assert_within(ws_resolved, candidate)
            continue
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
        except OSError:
            continue
        text = text.strip()
        if not text:
            continue
        if len(text) > max_chars:
            suffix = "... [truncated]"
            if max_chars <= len(suffix):
                return suffix[:max_chars]
            return text[: max_chars - len(suffix)].rstrip() + suffix
        return text
    return ""


def _scrubbed_env() -> dict[str, str]:
    """Copy the environment without credential-bearing variables."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if any(marker in upper for marker in _SECRET_MARKERS):
            continue
        env[key] = value
    return env


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.kill()
    except ProcessLookupError:  # pragma: no cover - already reaped
        pass


def _run_hook_command(
    command: str,
    payload: dict,
    workspace: Optional[Path],
    timeout_s: float,
) -> tuple[Optional[int], str, str]:
    """Run one hook command; ``code`` is ``None`` on timeout."""
    proc = subprocess.Popen(
        command,
        shell=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        cwd=str(workspace) if workspace is not None else None,
        env=_scrubbed_env(),
    )
    try:
        stdout, stderr = proc.communicate(json.dumps(payload), timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=1.0)
        except (subprocess.TimeoutExpired, ValueError):  # pragma: no cover
            stdout, stderr = "", ""
        return None, stdout or "", stderr or ""
    return proc.returncode, stdout or "", stderr or ""


def run_hooks(
    tree: HarnessTree,
    event: str,
    payload: dict,
    *,
    workspace: Optional[Path] = None,
    timeout_s: float = 10.0,
) -> HookOutcome:
    """Run every hook matching ``event``; deny on exit 2, JSON deny, or timeout."""
    if event not in HOOK_EVENTS:
        raise ValueError(f"Unknown hook event '{event}'")
    entries = tree.hooks.get(event) or []
    if not entries:
        return HookOutcome(allowed=True)

    target = str(payload.get("tool") or payload.get("event") or "")
    warnings: list[str] = []

    for hook in entries:
        matcher = str(hook.get("matcher") or "*").strip()
        if matcher and matcher != "*":
            try:
                if not re.search(matcher, target):
                    continue
            except re.error:
                if matcher != target:
                    continue

        command = str(hook.get("command") or "").strip()
        if not command:
            continue

        strict = hook.get("strict") is True
        try:
            hook_timeout = float(hook.get("timeout_s") or timeout_s)
        except (TypeError, ValueError):
            hook_timeout = timeout_s

        code, stdout, stderr = _run_hook_command(command, payload, workspace, hook_timeout)

        if code is None:
            return HookOutcome(
                allowed=False,
                reason=f"hook timed out after {hook_timeout:g}s",
                output=stdout,
            )

        if code == 2:
            reason = stderr.strip() or stdout.strip() or "blocked by hook"
            return HookOutcome(allowed=False, reason=reason, output=stdout)

        if code == 0:
            try:
                parsed = json.loads(stdout)
            except (json.JSONDecodeError, TypeError):
                parsed = None
            if isinstance(parsed, dict) and parsed.get("allow") is False:
                reason = str(parsed.get("reason") or "blocked by hook")
                return HookOutcome(allowed=False, reason=reason, output=stdout)
            continue

        message = (stderr.strip() or stdout.strip() or f"hook exited {code}")
        if strict:
            return HookOutcome(allowed=False, reason=message, output=stdout)
        warnings.append(message)

    return HookOutcome(allowed=True, output="\n".join(warnings))


def compose_harness_context(
    tree: HarnessTree,
    *,
    agent_mode: str = "build",
    workspace: Optional[Path] = None,
    include_workspace_context: bool = False,
    experience_text: str = "",
) -> str:
    """Build the compact system context injected before a task."""
    plan_mode = agent_mode.strip().lower() == "plan"
    parts: list[str] = [
        "[AGENT MODE: PLAN (READ-ONLY)]" if plan_mode else "[AGENT MODE: BUILD]"
    ]
    if plan_mode:
        parts.append("Plan mode: inspect and propose only; no writes or mutating commands.")

    memory_body = tree.memory
    if _MEMORY_APPEND_HEADER in memory_body:
        base_mem, proj_mem = memory_body.split(_MEMORY_APPEND_HEADER, 1)
        base_budget = 450 if include_workspace_context else 250
        proj_budget = 800 if include_workspace_context else 300
        clipped_base = _clip(base_mem, base_budget)
        clipped_proj = _clip(proj_mem, proj_budget)
        memory_text = (
            f"{clipped_base}\n\n{_MEMORY_APPEND_HEADER}\n{clipped_proj}".strip()
            if clipped_proj
            else clipped_base
        )
    else:
        memory_text = _clip(memory_body, _DOC_BUDGETS["memory"])

    docs = (
        ("Guardrails", _clip(tree.guardrails, _DOC_BUDGETS["guardrails"])),
        ("Tools", _clip(tree.tool_guidance, _DOC_BUDGETS["tool_guidance"])),
        ("Memory", memory_text),
    )
    for heading, body in docs:
        if body:
            parts.append(f"## {heading}\n{body}")

    if tree.skills:
        lines = ["## Skills (call load_skill <name> to activate)"]
        for name, spec in tree.skills.items():
            line = f"- {name}: {_one_line(spec.description, _SKILL_LINE_WIDTH)}"
            lines.append(line.rstrip(": "))
        parts.append("\n".join(lines))

    if tree.subagents or tree.scripts:
        agents = ", ".join(
            f"{name}({tree.subagents[name].get('mode') or 'build'}"
            f"/{tree.subagents[name].get('route') or 'unrouted'})"
            for name in sorted(tree.subagents)
        )
        scripts = ", ".join(sorted(tree.scripts))
        parts.append(f"Subagents: {agents or 'none'} | Scripts: {scripts or 'none'}")

    if include_workspace_context and workspace is not None:
        snippet = discover_workspace_context(workspace)
        if snippet:
            parts.append("## Workspace context\n" + snippet)

    if experience_text.strip():
        parts.append("## Experience\n" + experience_text.strip())

    context = "\n\n".join(part for part in parts if part.strip())
    limit = _CONTEXT_LIMIT if not (include_workspace_context or experience_text.strip()) else 6000
    if len(context) > limit:
        context = context[: limit - 2].rstrip() + "\n…"
    return context


def _atomic_write_text(path: Path, content: str, *, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:  # pragma: no cover - best effort cleanup
            pass
        raise


_SCAFFOLD_MEMORY = (
    "# Project memory\n\n"
    "Project-specific conventions for this workspace. Anything here appends to the\n"
    "standing engineering memory; it never replaces it.\n\n"
    "- Language and framework:\n"
    "- Test command:\n"
    "- Protected paths:\n"
)


def _slug_domain(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]+", "-", (raw or "").strip().lower()).strip("-_")
    return cleaned or "general"


def load_project_harness_config(workspace: Optional[Path]) -> dict:
    """Load optional ``<workspace>/.nexus/config.json`` with safe defaults."""
    default_domain = _slug_domain(Path(workspace).name) if workspace is not None else "general"
    cfg: dict = {
        "domain": default_domain,
        "verify_cmd": [],
        "auto_h2": False,
        "proposer_route": "free-reason",
        "composer_route": "reason",
        "configured": False,
    }
    if workspace is None:
        return cfg
    ws = Path(workspace).expanduser()
    nexus_dir = ws / ".nexus"
    if not nexus_dir.is_dir() or nexus_dir.is_symlink():
        return cfg
    cfg["auto_h2"] = True
    cfg_path = _layer_file(nexus_dir, "config.json")
    if cfg_path is None:
        return cfg
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return cfg
    if not isinstance(raw, dict):
        return cfg
    cfg["configured"] = True
    if raw.get("domain"):
        cfg["domain"] = _slug_domain(str(raw["domain"]))
    raw_verify = raw.get("verify_cmd")
    if isinstance(raw_verify, list):
        cfg["verify_cmd"] = [str(part).strip() for part in raw_verify if str(part).strip()]
    elif isinstance(raw_verify, str) and raw_verify.strip():
        try:
            cfg["verify_cmd"] = shlex.split(raw_verify.strip())
        except ValueError:
            cfg["verify_cmd"] = []
    if "auto_h2" in raw:
        cfg["auto_h2"] = bool(raw["auto_h2"])
    if raw.get("proposer_route"):
        cfg["proposer_route"] = str(raw["proposer_route"]).strip()
    if raw.get("composer_route"):
        cfg["composer_route"] = str(raw["composer_route"]).strip()
    return cfg


def scaffold_project_harness(workspace: Path, *, overwrite: bool = False) -> Path:
    """Create ``<workspace>/.nexus`` with memory, config, hooks, skills and scripts."""
    target = Path(workspace) / ".nexus"
    if target.is_symlink():
        raise ValueError(f"Refusing symlinked harness directory: {target}")

    (target / "skills").mkdir(parents=True, exist_ok=True)
    (target / "scripts").mkdir(parents=True, exist_ok=True)

    memory = target / "memory.md"
    if overwrite or not memory.exists():
        _atomic_write_text(memory, _SCAFFOLD_MEMORY)

    hooks = target / "hooks.json"
    if overwrite or not hooks.exists():
        payload = {"version": "1.0", "hooks": _scaffold_hook_map()}
        _atomic_write_text(hooks, json.dumps(payload, indent=2) + "\n")

    config = target / "config.json"
    if overwrite or not config.exists():
        cfg_payload = {
            "domain": _slug_domain(Path(workspace).name),
            "verify_cmd": [],
            "auto_h2": True,
            "proposer_route": "free-reason",
            "composer_route": "reason",
        }
        _atomic_write_text(config, json.dumps(cfg_payload, indent=2) + "\n")

    return target


def harness_status_dict(
    tree: HarnessTree,
    *,
    workspace: Optional[Path] = None,
    agent_mode: str = "build",
) -> dict:
    """JSON-ready harness status for ``--envelope`` and ``nexus doctor``."""
    components = {
        "system_prompt": bool(tree.system_prompt.strip()),
        "guardrails": bool(tree.guardrails.strip()),
        "tool_guidance": bool(tree.tool_guidance.strip()),
        "memory": bool(tree.memory.strip()),
        "hooks": bool(tree.hooks),
        "skills": bool(tree.skills),
        "scripts": bool(tree.scripts),
        "subagents": bool(tree.subagents),
    }
    missing = [name for name in HARNESS_COMPONENTS if not components[name]]

    workspace_context = False
    if workspace is not None:
        try:
            workspace_context = bool(discover_workspace_context(workspace))
        except ValueError:
            workspace_context = False

    project_cfg = load_project_harness_config(workspace)
    return {
        "agent_mode": "plan" if agent_mode.strip().lower() == "plan" else "build",
        "components": components,
        "complete": not missing,
        "missing": missing,
        "hook_events": list(HOOK_EVENTS),
        "hooks": {event: len(tree.hooks.get(event) or []) for event in HOOK_EVENTS},
        "skills": {name: spec.description for name, spec in tree.skills.items()},
        "subagents": {
            name: {
                "mode": str(spec.get("mode") or ""),
                "route": str(spec.get("route") or ""),
                "description": str(spec.get("description") or ""),
            }
            for name, spec in tree.subagents.items()
        },
        "scripts": sorted(tree.scripts),
        "sources": list(tree.sources),
        "workspace": str(workspace) if workspace is not None else None,
        "workspace_context": workspace_context,
        "config": project_cfg,
    }


def render_harness_status(
    tree: HarnessTree,
    *,
    workspace: Optional[Path] = None,
    agent_mode: str = "build",
    width: int = 88,
) -> str:
    """Render the harness status as an exact-width wireframe panel."""
    width = max(40, int(width))
    status = harness_status_dict(tree, workspace=workspace, agent_mode=agent_mode)
    components = status["components"]
    present = sum(1 for name in HARNESS_COMPONENTS if components[name])
    inner = width - 4

    glyphs = {"system_prompt": "prompt", "tool_guidance": "tools", "memory": "memory"}
    badges = []
    for name in HARNESS_COMPONENTS:
        label = glyphs.get(name, name)
        badges.append(f"{label} {'✓' if components[name] else '✗'}")

    hook_total = sum(status["hooks"].values())
    lines = [
        _one_line(
            f"Mode: {status['agent_mode'].upper()} · Components {present}/{len(HARNESS_COMPONENTS)}"
            f" · Hooks {hook_total}",
            inner,
        ),
        _one_line(" · ".join(badges), inner),
        _one_line(
            f"Skills {len(tree.skills)} · Subagents {len(tree.subagents)}"
            f" · Scripts {len(tree.scripts)}",
            inner,
        ),
        _one_line("Skills: " + (", ".join(tree.skills) or "none"), inner),
        _one_line("Agents: " + (", ".join(tree.subagents) or "none"), inner),
    ]

    if workspace is not None:
        suffix = " (context loaded)" if status["workspace_context"] else ""
        lines.append(_one_line(f"Workspace: {workspace}{suffix}", inner))
        pcfg = status.get("config") or {}
        if pcfg.get("configured") or pcfg.get("verify_cmd"):
            v_str = " ".join(pcfg.get("verify_cmd") or []) or "(none)"
            auto_label = "on" if pcfg.get("auto_h2") else "off"
            lines.append(
                _one_line(
                    f"Auto-H2: {auto_label} · domain={pcfg.get('domain', 'general')} · verify={v_str}",
                    inner,
                )
            )
    if status["missing"]:
        lines.append(_one_line("Missing: " + ", ".join(status["missing"]), inner))

    footer = "complete" if status["complete"] else f"incomplete: {len(status['missing'])} missing"
    return render_panel(lines, title="NEXUS HARNESS", footer=footer, width=width)


__all__ = [
    "BUILTIN_HARNESS_DIR",
    "HARNESS_COMPONENTS",
    "HOOK_EVENTS",
    "USER_HARNESS_DIR",
    "USER_SKILLS_DIR",
    "HarnessTree",
    "HookOutcome",
    "load_project_harness_config",
    "SkillSpec",
    "compose_harness_context",
    "discover_workspace_context",
    "harness_status_dict",
    "load_harness_tree",
    "load_skill_body",
    "parse_skill_frontmatter",
    "render_harness_status",
    "run_hooks",
    "scaffold_project_harness",
]
