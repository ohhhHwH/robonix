# SPDX-License-Identifier: MulanPSL-2.0
"""Task-verification handoff schema — Python mirror of the Rust crate.

Field names, ``schema_version`` and the :func:`plan_key` algorithm MUST stay
byte-identical with ``system/task-verification`` (Rust) so a request written by
Liaison links to the plans written by the Executor and the results written here.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
HANDOFF_DIR = "task-verification"

# Result verdicts, matching the Rust `GoalStatus` enum.
GOAL_ACHIEVED = "achieved"
GOAL_FAILED = "failed"
GOAL_UNKNOWN = "unknown"
_GOAL_STATUSES = (GOAL_ACHIEVED, GOAL_FAILED, GOAL_UNKNOWN)


def boot_id() -> str | None:
    """The deployment run id, or ``None`` when not running under ``rbnx boot``."""
    value = os.environ.get("RBNX_BOOT_ID", "").strip()
    return value or None


def handoff_root() -> Path | None:
    """Resolve the per-boot handoff root, or ``None`` when unavailable.

    The verification process is only ever launched under ``rbnx boot``, so
    ``RBNX_INVOCATION_CWD`` and ``RBNX_BOOT_ID`` are expected to be present.
    """
    manifest = os.environ.get("RBNX_INVOCATION_CWD", "").strip()
    boot = (os.environ.get("RBNX_BOOT_ID", "").strip())
    if not manifest or not boot:
        return None
    return Path(manifest) / "rbnx-boot" / HANDOFF_DIR / boot


def plan_key(boot: str, session_id: str, plan_id: str) -> str:
    """Stable plan-record key: ``sha256(boot \\0 session \\0 plan)`` in hex.

    Byte-identical to the Rust ``handoff::plan_key``.
    """
    return hashlib.sha256(
        boot.encode("utf-8")
        + b"\x00"
        + session_id.encode("utf-8")
        + b"\x00"
        + plan_id.encode("utf-8")
    ).hexdigest()


def requests_dir(root: Path) -> Path:
    return root / "requests"


def plans_dir(root: Path) -> Path:
    return root / "plans"


def results_dir(root: Path) -> Path:
    return root / "results"


def plan_path(root: Path, boot: str, session_id: str, plan_id: str) -> Path:
    return plans_dir(root) / f"{plan_key(boot, session_id, plan_id)}.json"


def result_path(root: Path, execution_id: str) -> Path:
    return results_dir(root) / f"{execution_id}.json"


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write(path: Path, data: Any) -> None:
    """Write JSON, replacing ``path`` only after a full ``fsync`` + rename.

    Mirrors the Rust writer: stage a unique temp file in the same directory,
    flush and fsync it, then atomically rename it into place.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{time_ns()}.tmp")
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def time_ns() -> int:
    import time

    return time.time_ns()
