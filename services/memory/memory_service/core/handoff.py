"""Task-verification handoff directory resolution for the memory service.

Mirrors the layout of ``robonix_task_verification::handoff`` (Rust) and the
``task_verifier`` Python mirror so the memory service can find the same
``requests/`` and ``results/`` files the Liaison and verification processes
share — without importing the other service's package.

The gate is on only under ``rbnx boot`` with the feature switched on, exactly
like the writers: no ``RBNX_INVOCATION_CWD`` / ``RBNX_BOOT_ID`` /
``ROBONIX_TASK_VERIFICATION_ENABLED`` means "verification disabled" and plan
writes fall back to the immediate-commit path.
"""

from __future__ import annotations

import os
from pathlib import Path

HANDOFF_DIR = "task-verification"


def enabled() -> bool:
    """Whether task-level verification is switched on for this deployment."""
    return os.environ.get("ROBONIX_TASK_VERIFICATION_ENABLED", "") in (
        "1", "true", "yes", "on",
    )


def handoff_root() -> Path | None:
    """Resolve the per-boot handoff root, or ``None`` when unavailable."""
    if not enabled():
        return None
    manifest = os.environ.get("RBNX_INVOCATION_CWD", "").strip()
    boot = os.environ.get("RBNX_BOOT_ID", "").strip()
    if not manifest or not boot:
        return None
    return Path(manifest) / "rbnx-boot" / HANDOFF_DIR / boot


def requests_dir(root: Path) -> Path:
    return root / "requests"


def results_dir(root: Path) -> Path:
    return root / "results"
