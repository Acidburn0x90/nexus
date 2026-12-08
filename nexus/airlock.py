"""Airlock / EdgeCitadel provenance-DAG fault containment (`arXiv:2611.06727`).

Enforces monotonic vertical permission narrowing across parent->child delegation
spans and tracks horizontal read/write data provenance edges so an alert on one
branch quarantines only the tainted subgraph while preserving healthy siblings.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import posixpath
import threading
from typing import Any, Optional

_READ_TOOLS = frozenset({"read_file", "list_dir", "glob_files", "grep_search", "load_skill"})
_WRITE_TOOLS = frozenset({"write_file", "edit_file", "send_file"})


def _normalize_resource(raw: str) -> str:
    """Normalize a workspace-relative resource path without stripping leading dots on dotfiles."""
    text = str(raw or "").replace("\\", "/").strip()
    if not text:
        return ""
    if text.startswith("/"):
        return text
    norm = posixpath.normpath(text)
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


@dataclass(frozen=True)
class PermissionScope:
    """Monotonically narrowable vertical delegation permission boundary."""

    allow_writes: bool = True
    allow_commands: bool = True
    allowed_prefixes: tuple[str, ...] = ()

    def narrow(self, child: Optional[PermissionScope]) -> PermissionScope:
        """Return a child scope that can only restrict (never widen) this parent scope."""
        if child is None:
            return self
        allow_w = self.allow_writes and child.allow_writes
        allow_c = self.allow_commands and child.allow_commands
        if not self.allowed_prefixes:
            prefixes = tuple(_normalize_resource(cp) for cp in child.allowed_prefixes if _normalize_resource(cp))
        elif not child.allowed_prefixes:
            prefixes = tuple(_normalize_resource(pp) for pp in self.allowed_prefixes if _normalize_resource(pp))
        else:
            parent_norm = tuple(_normalize_resource(pp).rstrip("/") for pp in self.allowed_prefixes if _normalize_resource(pp))
            child_norm = tuple(_normalize_resource(cp) for cp in child.allowed_prefixes if _normalize_resource(cp))
            prefixes = tuple(
                cp
                for cp in child_norm
                if any(cp.rstrip("/") == pp or cp.startswith(pp + "/") for pp in parent_norm)
            )
            if not prefixes:
                prefixes = ("__DENY_ALL__",)
        return PermissionScope(
            allow_writes=allow_w,
            allow_commands=allow_c,
            allowed_prefixes=prefixes,
        )


class AirlockController:
    """Runtime controller combining vertical permission trees and horizontal provenance DAGs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scopes: dict[str, PermissionScope] = {}
        self._children: dict[str, set[str]] = {}
        self._data_edges: dict[str, set[str]] = {}
        self._last_writer: dict[str, str] = {}
        self._quarantined: dict[str, str] = {}

    def register_span(
        self,
        span_id: str,
        *,
        parent_id: Optional[str] = None,
        scope: Optional[PermissionScope] = None,
    ) -> PermissionScope:
        with self._lock:
            parent_scope = self._scopes.get(parent_id) if parent_id else None
            effective = parent_scope.narrow(scope) if parent_scope else (scope or PermissionScope())
            self._scopes[span_id] = effective
            self._children.setdefault(span_id, set())
            self._data_edges.setdefault(span_id, set())
            if parent_id:
                self._children.setdefault(parent_id, set()).add(span_id)
                if parent_id in self._quarantined:
                    self._quarantined[span_id] = f"inherited from quarantined parent {parent_id}"
            return effective

    def is_quarantined(self, span_id: str) -> bool:
        with self._lock:
            return span_id in self._quarantined

    def check_permission(
        self, span_id: str, tool_name: str, target_path: str = ""
    ) -> tuple[bool, str]:
        with self._lock:
            if span_id in self._quarantined:
                return False, f"span '{span_id}' is quarantined: {self._quarantined[span_id]}"
            scope = self._scopes.get(span_id)
            if scope is None:
                return True, ""
            if tool_name in _WRITE_TOOLS and not scope.allow_writes:
                return False, f"Airlock denied write tool '{tool_name}' for span '{span_id}'"
            if tool_name == "run_command" and not scope.allow_commands:
                return False, f"Airlock denied run_command for span '{span_id}'"
            if scope.allowed_prefixes and (
                target_path or tool_name in ((_READ_TOOLS - {"load_skill"}) | _WRITE_TOOLS)
            ):
                norm = _normalize_resource(target_path or ".")
                if not norm or norm == ".." or norm.startswith("../") or norm.startswith("/"):
                    return False, f"Airlock denied invalid path '{target_path}'"
                if not any(
                    norm == _normalize_resource(p).rstrip("/")
                    or norm.startswith(_normalize_resource(p).rstrip("/") + "/")
                    for p in scope.allowed_prefixes
                ):
                    return False, f"Airlock denied path '{target_path}' outside allowed prefixes"
            return True, ""

    def record_write(self, span_id: str, resource: str) -> None:
        norm = _normalize_resource(resource)
        if not norm:
            return
        with self._lock:
            self._last_writer[norm] = span_id

    def record_read(self, span_id: str, resource: str) -> None:
        norm = _normalize_resource(resource)
        if not norm:
            return
        with self._lock:
            writer = self._last_writer.get(norm)
            if writer and writer != span_id:
                self._data_edges.setdefault(writer, set()).add(span_id)
                if writer in self._quarantined and span_id not in self._quarantined:
                    self._quarantined[span_id] = f"tainted read of '{norm}' from {writer}"

    def record_data_flow(self, src_span: str, dst_span: str) -> None:
        if not src_span or not dst_span or src_span == dst_span:
            return
        with self._lock:
            self._data_edges.setdefault(src_span, set()).add(dst_span)
            if src_span in self._quarantined and dst_span not in self._quarantined:
                self._quarantined[dst_span] = f"tainted data flow from {src_span}"

    def quarantine_on_alert(self, alert_span_id: str, reason: str) -> dict[str, Any]:
        """Compute minimal tainted subgraph via BFS across vertical + horizontal edges."""
        with self._lock:
            tainted: set[str] = set()
            queue: deque[str] = deque([alert_span_id])
            while queue:
                cur = queue.popleft()
                if cur in tainted:
                    continue
                tainted.add(cur)
                if cur not in self._quarantined:
                    self._quarantined[cur] = reason
                for child in self._children.get(cur, ()):
                    if child not in tainted:
                        queue.append(child)
                for dst in self._data_edges.get(cur, ()):
                    if dst not in tainted:
                        queue.append(dst)
            all_spans = set(self._scopes.keys()) | tainted
            preserved = sorted(all_spans - tainted)
            return {
                "alert_span": alert_span_id,
                "reason": reason,
                "quarantined": sorted(tainted),
                "preserved": preserved,
            }
