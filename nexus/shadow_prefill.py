"""ShadowPrefill local-only asynchronous KV-cache warm-up (`arXiv:2611.13176`).

Issues lightweight `max_tokens=1` warm-up prefills to idle local HTTP routes
(`127.0.0.1`, `localhost`, `[::1]`, or Tailscale `100.64.0.0/10`) during per-step
routing so escalations find warm KV prefix caches without spending cloud credits.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import threading
import time
from typing import Any, Callable, Iterable, Optional
from urllib.parse import urlparse
import urllib.request

_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
_LOCAL_BACKENDS = frozenset({"openai-compat", "colibri", "ollama"})


def _is_local_endpoint(url: str) -> bool:
    """Return True only for loopback or Tailscale CGNAT HTTP(S) hosts (never public cloud URLs)."""
    if not url:
        return False
    try:
        parsed = urlparse(url if "://" in url else f"http://{url}")
        if parsed.scheme.lower() not in ("http", "https"):
            return False
        host = (parsed.hostname or "").strip().lower()
    except Exception:
        return False
    if not host:
        return False
    if host in _LOCAL_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or (ip in _TAILSCALE_NET)
    except ValueError:
        return False


def _default_sender(endpoint: str, backend: str, model: str, prefix: str, timeout_s: float) -> bool:
    base = endpoint.rstrip("/")
    if backend == "ollama":
        for suffix in ("/api/chat", "/api/generate"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        url = f"{base}/api/generate"
        payload = {"model": model, "prompt": prefix, "stream": False, "options": {"num_predict": 1}}
    else:
        url = base if base.endswith("/chat/completions") else f"{base}/v1/chat/completions"
        if base.endswith("/v1"):
            url = f"{base}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prefix}],
            "max_tokens": 1,
            "stream": False,
        }
    parsed_url = urlparse(url)
    if parsed_url.scheme.lower() not in ("http", "https"):
        return False
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        return 200 <= int(getattr(resp, "status", 200)) < 300


class ShadowPrefillController:
    """Thread-safe warm-prefill scheduler with TTL deduplication and busy-route guards."""

    def __init__(self, *, ttl_s: float = 45.0) -> None:
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._recent: dict[tuple[str, str, str], float] = {}
        self._busy_routes: set[str] = set()

    def mark_busy(self, route_key: str, busy: bool = True) -> None:
        with self._lock:
            if busy:
                self._busy_routes.add(route_key)
            else:
                self._busy_routes.discard(route_key)

    def select_warm_targets(
        self,
        current_route: str,
        routes_data: dict,
        *,
        busy_routes: Iterable[str] = (),
        health_tracker: Optional[Any] = None,
        max_targets: int = 1,
    ) -> list[tuple[str, dict]]:
        routes = (routes_data or {}).get("routes") or {}
        with self._lock:
            busy_set = set(self._busy_routes) | set(busy_routes)
        out: list[tuple[str, dict]] = []
        for rkey, cfg in routes.items():
            if rkey == current_route or rkey in busy_set or not isinstance(cfg, dict):
                continue
            backend = str(cfg.get("backend") or "").strip().lower()
            endpoint = str(cfg.get("endpoint") or "").strip()
            if backend not in _LOCAL_BACKENDS or not _is_local_endpoint(endpoint):
                continue
            if cfg.get("api_key_file") or cfg.get("api_key_env") or cfg.get("api_key"):
                continue
            tier = str(cfg.get("quota_tier") or "").strip().upper()
            if tier and tier != "LOCAL":
                continue
            if health_tracker is not None:
                try:
                    if health_tracker.is_cooled_down(
                        endpoint=endpoint, route_key=rkey, model=str(cfg.get("model") or "")
                    ):
                        continue
                except Exception:
                    pass
            out.append((rkey, cfg))
            if len(out) >= max_targets:
                break
        return out

    def schedule_warm_prefill(
        self,
        prompt: str,
        *,
        current_route: str,
        routes_data: dict,
        enabled: bool = False,
        system_prefix: str = "",
        busy_routes: Iterable[str] = (),
        sender_fn: Optional[Callable[[str, str, str, str, float], bool]] = None,
        health_tracker: Optional[Any] = None,
        async_dispatch: bool = True,
        max_targets: int = 1,
        timeout_s: float = 3.0,
    ) -> list[dict[str, Any]]:
        is_enabled = (
            enabled
            or bool((routes_data or {}).get("shadow_prefill"))
            or os.environ.get("NEXUS_SHADOW_PREFILL") == "1"
        )
        if not is_enabled:
            return []

        targets = self.select_warm_targets(
            current_route,
            routes_data,
            busy_routes=busy_routes,
            health_tracker=health_tracker,
            max_targets=max_targets,
        )
        if not targets:
            return []

        prefix_text = (system_prefix + "\n" + prompt).strip()[:512]
        prefix_hash = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:16]
        now = time.monotonic()
        sender = sender_fn or _default_sender
        records: list[dict[str, Any]] = []

        for rkey, cfg in targets:
            endpoint = str(cfg.get("endpoint") or "")
            backend = str(cfg.get("backend") or "")
            model = str(cfg.get("model") or "")
            dedup_key = (endpoint, model, prefix_hash)
            with self._lock:
                last_ts = self._recent.get(dedup_key, 0.0)
                if last_ts and (now - last_ts) < self.ttl_s:
                    records.append({"route": rkey, "model": model, "status": "skipped_cooldown"})
                    continue
                self._recent[dedup_key] = now

            if async_dispatch:
                def _run(ep=endpoint, bk=backend, md=model, px=prefix_text) -> None:
                    try:
                        sender(ep, bk, md, px, timeout_s)
                    except Exception:
                        pass

                threading.Thread(target=_run, daemon=True).start()
                records.append({"route": rkey, "model": model, "status": "scheduled"})
            else:
                ok = False
                try:
                    ok = bool(sender(endpoint, backend, model, prefix_text, timeout_s))
                except Exception:
                    ok = False
                records.append({"route": rkey, "model": model, "status": "sent" if ok else "failed"})

        return records


DEFAULT_SHADOW_PREFILL = ShadowPrefillController()
