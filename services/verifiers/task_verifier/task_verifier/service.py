# SPDX-License-Identifier: MulanPSL-2.0
"""Task-level verification process: lifecycle Service + background consumer.

Launched by ``rbnx boot`` from the deployment manifest ``service:`` list. It
pre-subscribes the configured RGB camera, then a background consumer watches the
handoff directory and, per closed task, captures one last frame, calls the VLM
once, and writes ``results/<execution_id>.json``.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from robonix_api import Err, Ok, Service

from . import schema
from .consumer import VerificationConsumer

log = logging.getLogger("task_verifier")

service = Service(id="task_verifier", namespace="robonix/service/verifier")

_config: dict | None = None
_consumer: VerificationConsumer | None = None
_consumer_thread: threading.Thread | None = None
_consumer_stop: asyncio.Event | None = None
_grabber = None  # grabber.FrameGrabber, created on activate


@service.on_init
def init(cfg: dict):
    """Validate config and the handoff root; do not open the camera yet."""
    global _config
    try:
        camera_provider = str((cfg.get("camera_provider_id") or "").strip())
        if not camera_provider:
            return Err("camera_provider_id is required")
        if schema.handoff_root() is None:
            return Err("RBNX_INVOCATION_CWD and RBNX_BOOT_ID must be set (run under rbnx boot)")
        # Reuse the verifier's model config parse (explicit block or catalog).
        from vlm_verifier.vlm import VlmConfig

        VlmConfig.parse(cfg.get("vlm"))  # raises on a bad block
        _config = {
            "camera_provider_id": camera_provider,
            "vlm": cfg.get("vlm"),
            "timeout_s": float(cfg.get("timeout_s") or 60.0),
            "poll_interval_s": float(cfg.get("poll_interval_s") or 0.5),
        }
    except (ValueError, TypeError) as exc:
        _config = None
        return Err(str(exc))
    return Ok()


@service.on_activate
def activate():
    """Pre-subscribe the RGB camera and start the background consumer."""
    global _grabber, _consumer, _consumer_thread, _consumer_stop
    if _config is None:
        raise RuntimeError("task_verifier is not initialized")

    from vlm_verifier.directory import CameraDirectory
    from vlm_verifier.vlm import VlmConfig

    from .grabber import FrameGrabber

    _grabber = FrameGrabber(lambda: CameraDirectory(), service.id)

    root = schema.handoff_root()
    config = VlmConfig.parse(_config["vlm"])
    camera_provider_id = _config["camera_provider_id"]

    # The camera is the service's own config, not the request's (empty) field.
    async def capture_frame():
        return await asyncio.to_thread(
            _grabber.grab_new_frame,
            camera_provider_id,
            deadline_s=_config["timeout_s"],
        )

    _consumer = VerificationConsumer(
        root,
        config,
        capture_frame,
        timeout=_config["timeout_s"],
        poll_interval=_config["poll_interval_s"],
    )
    _consumer_stop = asyncio.Event()
    _consumer_thread = threading.Thread(target=_run_consumer, name="task-verifier-consumer", daemon=True)
    _consumer_thread.start()
    log.info("task_verifier consumer started for camera %s", camera_provider_id)
    return Ok()


def _run_consumer() -> None:
    asyncio.run(_consumer.run(_consumer_stop))


@service.on_deactivate
def deactivate():
    """Stop the consumer loop; keep the camera subscription until shutdown."""
    global _consumer_stop
    if _consumer_stop is not None:
        _consumer_stop.set()
    return Ok()


@service.on_shutdown
def shutdown():
    """Release camera subscriptions and Atlas channels."""
    global _grabber
    if _grabber is not None:
        _grabber.close()
        _grabber = None
    return Ok()


def main():
    service.run()


if __name__ == "__main__":
    main()
