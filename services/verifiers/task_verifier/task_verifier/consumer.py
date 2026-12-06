# SPDX-License-Identifier: MulanPSL-2.0
"""Background consumer: handoff directory -> one VLM call -> result record.

For each request that Liaison has closed, it waits until every ordered plan has
reached a terminal state (the Executor wrote a ``plans/<plan_key>.json`` with
``plan_complete``), captures one last frame, calls the VLM exactly once, and
writes ``results/<execution_id>.json``. Idempotent per ``execution_id``.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import schema
from .verify import build_result, unknown_result, verify_once

log = logging.getLogger("task_verifier.consumer")

# Capture callback: () -> (jpeg_bytes | None, frame_source). The camera identity
# comes from the service's own config, never from the request (Liaison leaves
# camera_provider_id empty).
CaptureFn = Callable[[], Awaitable[tuple[bytes | None, str]]]


def request_path(root: Path, execution_id: str) -> Path:
    return schema.requests_dir(root) / f"{execution_id}.json"


def plans_complete(root: Path, request: dict[str, Any]) -> bool:
    """True once every ordered plan has a terminal ``plan_complete`` record."""
    for plan_id in request.get("plan_ids", []):
        path = schema.plan_path(root, request["boot_id"], request["session_id"], plan_id)
        if not path.is_file():
            return False
        record = schema.read_json(path)
        if not record.get("plan_complete"):
            return False
    return True


class VerificationConsumer:
    """Poll the handoff requests and verify each closed, fully-planned task once."""

    def __init__(
        self,
        root: Path,
        config,
        capture_frame: CaptureFn,
        *,
        timeout: float,
        poll_interval: float = 0.5,
    ) -> None:
        self.root = root
        self.config = config
        self.capture_frame = capture_frame
        self.timeout = timeout
        self.poll_interval = poll_interval
        self._done: set[str] = set()

    def request_ids(self) -> list[str]:
        directory = schema.requests_dir(self.root)
        if not directory.is_dir():
            return []
        return sorted(path.stem for path in directory.glob("*.json"))

    async def verify_one(self, request: dict[str, Any]) -> dict[str, Any]:
        """Capture a frame and call the VLM once; every failure degrades to ``unknown``."""
        jpeg, source = await self.capture_frame()
        if jpeg is None:
            return unknown_result(request, "no usable last frame", model_called=False)
        try:
            verdict = await verify_once(
                self.config, request["question"], request["final_text"], jpeg, self.timeout
            )
            return build_result(request, verdict, model_called=True, frame_source=source)
        except (asyncio.TimeoutError, ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            return unknown_result(
                request, f"verification unavailable: {type(exc).__name__}", model_called=True
            )

    async def run(self, stop: asyncio.Event) -> None:
        """Process new requests until ``stop`` is set."""
        while not stop.is_set():
            try:
                await self._poll_once()
            except Exception:  # noqa: BLE001 — a bad record must not kill the loop
                log.exception("verification poll failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.poll_interval)
            except asyncio.TimeoutError:
                pass

    async def _poll_once(self) -> None:
        for execution_id in self.request_ids():
            if execution_id in self._done:
                continue
            if schema.result_path(self.root, execution_id).is_file():
                self._done.add(execution_id)
                continue
            try:
                request = schema.read_json(request_path(self.root, execution_id))
            except (ValueError, OSError):
                log.exception("unreadable request %s", execution_id)
                continue
            if not plans_complete(self.root, request):
                continue
            result = await self.verify_one(request)
            schema.atomic_write(schema.result_path(self.root, execution_id), result)
            self._done.add(execution_id)
            log.info("verification result for %s: %s", execution_id, result["goal_status"])
