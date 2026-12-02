# SPDX-License-Identifier: MulanPSL-2.0
"""Wait for a raw RGB frame that is provably delivered after a close boundary.

Reuses ``vlm_verifier.camera`` for Atlas resolution and JPEG encoding, but
replaces ``CameraPool.capture``'s cached-latest path with a frame that must be
delivered after the task closed — checked by local receive sequence, source
stamp, camera identity and connection generation — within a monotonic deadline.
The frozen raw frame is encoded exactly once, outside the lock.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any


@dataclass(frozen=True)
class Frame:
    """A raw RGB frame plus the metadata ``frame_is_usable`` needs."""

    message: Any          # raw sensor_msgs/Image, not yet encoded
    provider_id: str
    clock_epoch: int      # subscription generation (source switch / reconnect)
    sequence: int         # local receive order within this generation
    stamp_ns: int         # header.stamp in the camera's source-time domain
    received_mono_ns: int  # time.monotonic_ns() on receipt


@dataclass(frozen=True)
class FrameWindow:
    """The conditions a usable last frame must satisfy."""

    camera_provider_id: str
    clock_epoch: int
    sequence_at_close: int
    capture_after_ns: int
    deadline_mono_ns: int


def frame_is_usable(frame: Frame, window: FrameWindow) -> bool:
    """Accept a new source frame only inside the proven task window."""
    return (
        frame.provider_id == window.camera_provider_id
        and frame.clock_epoch == window.clock_epoch
        and frame.sequence > window.sequence_at_close
        and frame.stamp_ns > window.capture_after_ns
        and frame.received_mono_ns <= window.deadline_mono_ns
    )


class FrameGrabber:
    """Own one ROS subscription and return frames provably delivered after close.

    The subscription state is a plain dict guarded by a condition variable so
    the close-boundary and window logic is testable without ROS: tests push
    ``Frame``-shaped records into ``grabber._state`` the same way the callback
    does.
    """

    def __init__(self, atlas, consumer_id: str) -> None:
        self._atlas = atlas
        self._consumer_id = consumer_id
        self._condition = threading.Condition()
        # provider_id -> {"message", "sequence", "stamp_ns", "epoch"}
        self._state: dict[str, dict[str, Any]] = {}
        self._entries: dict[str, Any] = {}
        self._context = None
        self._node = None
        self._executor = None
        self._spin_thread = None
        self._stop = threading.Event()
        self._closed = False

    def _ensure_ros(self) -> None:
        if self._node is not None:
            return
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor

        self._context = Context()
        rclpy.init(context=self._context)
        self._node = rclpy.create_node("task_verifier_frame_grabber", context=self._context)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(target=self._spin, name="task-verifier-camera", daemon=True)
        self._spin_thread.start()

    def _spin(self) -> None:
        while not self._stop.is_set():
            try:
                self._executor.spin_once(timeout_sec=0.1)
            except Exception:  # noqa: BLE001
                if not self._stop.is_set():
                    break

    def _ensure_camera(self, provider_id: str) -> Any:
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image
        from vlm_verifier.camera import resolve_camera

        with self._condition:
            if self._closed:
                raise RuntimeError("frame grabber is closed")
            if provider_id in self._entries:
                return self._entries[provider_id]
            self._ensure_ros()
            channel = resolve_camera(self._atlas(), self._consumer_id, provider_id)
            state = self._state.setdefault(
                provider_id, {"message": None, "sequence": 0, "stamp_ns": 0, "epoch": 0}
            )

            def receive(message) -> None:
                stamp = getattr(getattr(message, "header", None), "stamp", None)
                stamp_ns = (stamp.sec * 1_000_000_000 + stamp.nanosec) if stamp else 0
                with self._condition:
                    state["sequence"] += 1
                    state["message"] = message
                    state["stamp_ns"] = stamp_ns
                    self._condition.notify_all()

            subscription = self._node.create_subscription(
                Image,
                channel.endpoint,
                receive,
                QoSProfile(
                    depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    durability=DurabilityPolicy.VOLATILE,
                ),
            )
            entry = SimpleNamespace(provider_id=provider_id, channel=channel, subscription=subscription)
            self._entries[provider_id] = entry
            return entry

    def grab_new_frame(
        self,
        provider_id: str,
        *,
        deadline_s: float,
    ) -> tuple[bytes | None, str]:
        """Wait for a raw frame that passes ``frame_is_usable``, then encode once.

        Returns ``(jpeg, source)``, or ``(None, "")`` when no usable frame
        arrives inside the deadline.
        """
        self._ensure_camera(provider_id)
        deadline_mono = time.monotonic_ns() + int(deadline_s * 1_000_000_000)
        state = self._state[provider_id]
        with self._condition:
            sequence_at_close = state["sequence"]
            capture_after_ns = state["stamp_ns"]
            epoch = state["epoch"]
            window = FrameWindow(
                provider_id, epoch, sequence_at_close, capture_after_ns, deadline_mono
            )
            while True:
                now = time.monotonic_ns()
                if now >= deadline_mono:
                    return None, ""
                message = state["message"]
                if message is not None and state["sequence"] > sequence_at_close:
                    frame = Frame(
                        message, provider_id, epoch, state["sequence"], state["stamp_ns"], now
                    )
                    if frame_is_usable(frame, window):
                        break
                self._condition.wait(timeout=0.1)
        try:
            from vlm_verifier.camera import encode_jpeg

            jpeg = encode_jpeg(frame.message)
        except ValueError:
            return None, ""
        source = f"{provider_id}:{frame.stamp_ns}"
        return jpeg, source

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            entries = list(self._entries.values())
            self._entries.clear()
            self._condition.notify_all()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2)
        if self._executor is not None:
            self._executor.shutdown()
        if self._node is not None:
            self._node.destroy_node()
        if self._context is not None and self._context.ok():
            self._context.shutdown()
        for entry in entries:
            entry.channel.close()
