"""Daemon thread that consumes task-verification results into the plan gate.

Runs only when the handoff root resolves (verification enabled under
``rbnx boot``).  It polls ``results/`` and, for each result, reads the matching
``requests/<execution_id>.json`` and calls ``PtdlStore.apply_verdict`` so the
staged plans are committed, recorded as a failure, or discarded.  Consumed
execution ids are remembered for the process lifetime (``apply_verdict`` is
also idempotent), so a result is never applied twice.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, Optional, Set

from . import handoff

log = logging.getLogger("scribe_mem")

POLL_INTERVAL_S = 0.5


def start_verdict_poller(ptdl, *, interval_s: float = POLL_INTERVAL_S):
    """Start the daemon thread, returning its stop Event (or None if disabled)."""
    root = handoff.handoff_root()
    if root is None:
        return None
    stop = threading.Event()
    thread = threading.Thread(
        target=_poll_loop,
        args=(ptdl, root, interval_s, stop),
        name="verdict-poller",
        daemon=True,
    )
    thread.start()
    log.info("verdict_poller: started on %s", root)
    return stop


def _poll_loop(ptdl, root, interval_s: float, stop: threading.Event) -> None:
    seen: Set[str] = set()
    while not stop.is_set():
        try:
            _drain(ptdl, root, seen)
        except Exception as e:  # noqa: BLE001 — poller must never die
            log.warning("verdict_poller: drain failed: %s: %s",
                        type(e).__name__, e)
        stop.wait(interval_s)


def _drain(ptdl, root, seen: Set[str]) -> None:
    results = handoff.results_dir(root)
    if not results.is_dir():
        return
    for path in sorted(results.glob("*.json")):
        execution_id = path.stem
        if execution_id in seen:
            continue
        result = _read_json(path)
        if result is None:
            continue
        request = _read_json(handoff.requests_dir(root) / f"{execution_id}.json")
        if request is None:
            # Request not written yet (or already gone); retry next tick.
            continue
        seen.add(execution_id)
        _apply(ptdl, execution_id, result, request)


def _apply(ptdl, execution_id: str, result: Dict[str, Any], request: Dict[str, Any]) -> None:
    goal_status = result.get("goal_status", "unknown")
    session_id = request.get("session_id", "") or result.get("session_id", "")
    plan_ids = request.get("plan_ids", []) or result.get("plan_ids", [])
    ptdl.apply_verdict(
        execution_id=execution_id,
        goal_status=goal_status,
        session_id=session_id,
        plan_ids=[str(p) for p in plan_ids],
        question=request.get("question", ""),
        failure_summary=result.get("failure_summary", ""),
        task_id=request.get("task_id", "") or result.get("task_id", ""),
        boot_id=request.get("boot_id", "") or result.get("boot_id", ""),
    )


def _read_json(path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        log.warning("verdict_poller: skip unreadable %s: %s", path.name, e)
        return None
