"""Octomind Cross-Session Trial Lifecycle (`Shadow -> Trial -> Active -> Retired`).

Supports <=400-char advisory guidance trials with deterministic control/treatment
arm assignment and Beta-Binomial posterior z-score gating (>2.5 SDs above noise_margin).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Optional

TRIAL_STATES = ("Shadow", "Trial", "Active", "Retired")
MAX_GUIDANCE_CHARS = 400
DEFAULT_TRIALS_PATH = Path.home() / ".local" / "state" / "nexus" / "trials.json"


def resolve_trials_path(override: Optional[Path] = None) -> Path:
    if override is not None:
        return Path(override)
    raw = os.environ.get("NEXUS_TRIALS_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_TRIALS_PATH


def load_trials(path: Optional[Path] = None) -> dict[str, Any]:
    target = resolve_trials_path(path)
    if not target.is_file():
        return {"schema_version": "1.0", "trials": {}}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("trials"), dict):
            return data
    except Exception:
        pass
    return {"schema_version": "1.0", "trials": {}}


def save_trials(data: dict[str, Any], path: Optional[Path] = None) -> Path:
    target = resolve_trials_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def create_trial(
    trial_id: str,
    guidance: str,
    *,
    path: Optional[Path] = None,
) -> dict[str, Any]:
    clean_id = trial_id.strip()
    if not clean_id:
        raise ValueError("trial_id cannot be empty")
    clean_guidance = guidance.strip()
    if not clean_guidance:
        raise ValueError("guidance cannot be empty")
    if len(clean_guidance) > MAX_GUIDANCE_CHARS:
        raise ValueError(f"advisory guidance exceeds {MAX_GUIDANCE_CHARS} chars ({len(clean_guidance)})")

    data = load_trials(path)
    if clean_id in data["trials"]:
        raise ValueError(f"trial already exists: {clean_id}")
    entry = {
        "id": clean_id,
        "guidance": clean_guidance,
        "state": "Shadow",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "control": {"passed": 0, "total": 0, "latency_ms_sum": 0.0},
        "treatment": {"passed": 0, "total": 0, "latency_ms_sum": 0.0},
    }
    data["trials"][clean_id] = entry
    save_trials(data, path)
    return entry


def assign_arm(trial_id: str, session_key: str) -> str:
    """Deterministic 50/50 split between control and treatment."""
    digest = hashlib.sha256(f"{trial_id}:{session_key}".encode("utf-8")).digest()
    return "treatment" if (digest[0] % 2 == 1) else "control"


def record_outcome(
    trial_id: str,
    arm: str,
    passed: bool,
    *,
    latency_ms: Optional[float] = None,
    path: Optional[Path] = None,
) -> dict[str, Any]:
    if arm not in ("control", "treatment"):
        raise ValueError(f"invalid arm: {arm!r}")
    data = load_trials(path)
    trial = data["trials"].get(trial_id)
    if not trial:
        raise KeyError(f"unknown trial: {trial_id}")
    if trial.get("state") == "Retired":
        raise ValueError(f"cannot record outcome for retired trial: {trial_id}")
    bucket = trial[arm]
    bucket["total"] = int(bucket.get("total", 0)) + 1
    if passed:
        bucket["passed"] = int(bucket.get("passed", 0)) + 1
    if latency_ms is not None:
        bucket["latency_ms_sum"] = float(bucket.get("latency_ms_sum", 0.0)) + float(latency_ms)
    trial["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_trials(data, path)
    return trial


def evaluate_trial(
    trial_id: str,
    *,
    noise_margin: float = 0.02,
    z_threshold: float = 2.5,
    min_samples: int = 10,
    path: Optional[Path] = None,
) -> dict[str, Any]:
    """Evaluate treatment vs control using Beta(1,1) posterior mean and combined SD."""
    data = load_trials(path)
    trial = data["trials"].get(trial_id)
    if not trial:
        raise KeyError(f"unknown trial: {trial_id}")

    c = trial["control"]
    t = trial["treatment"]
    nc = max(0, int(c.get("total", 0)))
    kc = max(0, min(int(c.get("passed", 0)), nc))
    nt = max(0, int(t.get("total", 0)))
    kt = max(0, min(int(t.get("passed", 0)), nt))

    # Beta(1, 1) posterior parameters
    ac, bc = kc + 1.0, (nc - kc) + 1.0
    at, bt = kt + 1.0, (nt - kt) + 1.0
    mc = ac / (ac + bc)
    mt = at / (at + bt)
    vc = (ac * bc) / (((ac + bc) ** 2) * (ac + bc + 1.0))
    vt = (at * bt) / (((at + bt) ** 2) * (at + bt + 1.0))
    sd = math.sqrt(vc + vt)
    diff = mt - mc
    z_score = (diff - noise_margin) / sd if sd > 0 else 0.0
    enough = nc >= min_samples and nt >= min_samples
    ready_to_promote = bool(enough and z_score >= z_threshold)

    return {
        "id": trial_id,
        "state": trial["state"],
        "control": {"passed": kc, "total": nc, "mean": round(mc, 4)},
        "treatment": {"passed": kt, "total": nt, "mean": round(mt, 4)},
        "delta": round(diff, 4),
        "noise_margin": noise_margin,
        "z_score": round(z_score, 3),
        "z_threshold": z_threshold,
        "min_samples": min_samples,
        "ready_to_promote": ready_to_promote,
    }


def promote_trial(
    trial_id: str,
    *,
    force: bool = False,
    path: Optional[Path] = None,
) -> dict[str, Any]:
    data = load_trials(path)
    trial = data["trials"].get(trial_id)
    if not trial:
        raise KeyError(f"unknown trial: {trial_id}")
    cur = trial["state"]
    if cur == "Shadow":
        nxt = "Trial"
    elif cur == "Trial":
        ev = evaluate_trial(trial_id, path=path)
        if not force and not ev["ready_to_promote"]:
            raise ValueError(
                f"trial {trial_id!r} did not pass posterior gate (z={ev['z_score']}, min_samples={ev['min_samples']})"
            )
        nxt = "Active"
    else:
        raise ValueError(f"cannot promote trial in state {cur!r}")

    trial["state"] = nxt
    trial["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_trials(data, path)
    return trial


def retire_trial(trial_id: str, *, path: Optional[Path] = None) -> dict[str, Any]:
    data = load_trials(path)
    trial = data["trials"].get(trial_id)
    if not trial:
        raise KeyError(f"unknown trial: {trial_id}")
    trial["state"] = "Retired"
    trial["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_trials(data, path)
    return trial
