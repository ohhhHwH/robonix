# SPDX-License-Identifier: MulanPSL-2.0
"""Keep the sensor callbacks independent of disk I/O."""
from __future__ import annotations

import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from uuid import uuid4

from .writers import CALIBRATION, select_writer, validate_sample


@dataclass
class Sample:
    message: object
    steady_ns: int
    unix_ns: int
    source_ns: int | None


def _timestamp(message):
    if hasattr(message, "timestamp_ns"):
        return int(message.timestamp_ns) or None
    if hasattr(message, "sampled_at_unix_s"):
        return round(message.sampled_at_unix_s * 1e9) or None
    stamp = getattr(getattr(message, "header", message), "stamp", None)
    if stamp is not None:
        return stamp.sec * 1_000_000_000 + stamp.nanosec or None
    return None


def _payload_size(msg):
    if hasattr(msg, "ByteSize"):
        return msg.ByteSize()
    size = 0
    for key in ("data", "ranges", "intensities", "position", "velocity", "effort"):
        field = getattr(msg, key, None)
        if field is not None and hasattr(field, "__len__"):
            size += len(field) * getattr(field, "itemsize", 1)
    return max(1024, size)


class _Stream:
    def __init__(self, recorder, binding):
        self.owner = recorder
        self.binding = binding
        self.sid = binding.stream_id
        self.static = binding.contract_id in CALIBRATION
        self.channel = None
        self.error = ""
        self.last_ns = time.monotonic_ns()
        self.ready = False
        self.calibration = None
        self.rate = Fraction(str(binding.options.get("max_hz", 0)))
        self.last_sequence = None
        self.last_stamp = None
        self.clock_reset = ""
        self.stopped = threading.Event()
        self.queue = queue.Queue(maxsize=recorder.queue_size)
        self.pending = 0
        self.reader = threading.Thread(target=self.open_stream, name=f"read:{self.sid}", daemon=True)
        self.worker = threading.Thread(target=self._write, name=f"write:{self.sid}")
        self.worker.start()
        self.reader.start()

    def open_stream(self):
        b = self.binding
        try:
            channel = self.owner.atlas.connect_channel(
                consumer_id=self.owner.consumer_id, provider_id=b.provider_id,
                contract_id=b.contract_id, transport=b.transport,
            )
            with self.owner.gate:
                if not self.stopped.is_set():
                    self.channel = channel
            if self.channel is None:
                channel.close()
                return
            if b.transport == "ros2":
                self.channel.subscribe(self.on_sample)
                return
            request = {}
            if b.contract_id.endswith("/clock/watch_status"):
                request = {"schema_version": b.options.get("schema_version", 1),
                           "domain_id": b.options["domain_id"]}
            for message in self.channel.call(request, timeout=None):
                if self.stopped.is_set():
                    return
                self.on_sample(message)
            if not self.stopped.is_set():
                self.error = "gRPC stream ended"
        except Exception as exc:  # noqa: BLE001 - report transport-specific exceptions to the manager
            if self.channel is None:
                self.channel = getattr(exc, "channel", None)
            if not self.stopped.is_set():
                self.error = str(exc) or type(exc).__name__

    def on_sample(self, message):
        steady, unix = time.monotonic_ns(), time.time_ns()
        try:
            if not self.ready:
                validate_sample(self.binding.contract_id, message)
            sample = Sample(message, steady, unix, _timestamp(message))
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            self.error = f"Invalid sample: {exc}"
            return
        with self.owner.gate:
            if self.stopped.is_set() or steady >= self.owner.stop_ns:
                return
            self.last_ns = steady
            self.ready = True
            if self.owner.dataset is None:
                if self.static:
                    self.calibration = sample
                return
            if self.static or steady >= self.owner.dataset.start_ns:
                self._enqueue(sample)

    def _enqueue(self, sample):
        owner = self.owner
        if self.sid not in owner.dataset.stats:
            owner.dataset.stats[self.sid] = Counter(received=0, written=0, rate_limited=0, dropped=0, failed=0)
        counts = owner.dataset.stats[self.sid]
        counts["received"] += 1
        elapsed = sample.steady_ns - owner.dataset.start_ns
        # Check the original stream even when the next sample will be skipped.
        sequence = getattr(sample.message, "sequence", None)
        if self.last_sequence is not None and sequence != self.last_sequence + 1:
            counts["sequence_gaps"] += 1
            counts.setdefault("first_sequence_gap", f"{self.last_sequence} -> {sequence}")
            counts.setdefault("first_sequence_gap_ns", elapsed)
        self.last_sequence = sequence
        stamp = sample.source_ns
        if stamp is not None:
            if self.last_stamp is not None and stamp < self.last_stamp:
                self.clock_reset = f"{self.last_stamp} -> {stamp}"
            self.last_stamp = stamp

        if self.rate:
            # Anchor windows to session start so input jitter cannot accumulate drift.
            slot = elapsed * self.rate.numerator // (1_000_000_000 * self.rate.denominator)
            if slot <= owner.last_slots.get(self.sid, -1):
                counts["rate_limited"] += 1
                return
            owner.last_slots[self.sid] = slot
        size = _payload_size(sample.message)
        if (self.queue.full() or self.pending + size > owner.stream_bytes
                or owner.pending + size > owner.total_bytes):
            counts["dropped"] += 1
            counts.setdefault("first_drop_ns", elapsed)
            counts["last_drop_ns"] = elapsed
            if self.binding.required:
                owner.failed.set()
            return
        self.pending += size
        owner.pending += size
        counts["peak_queue_bytes"] = max(counts["peak_queue_bytes"], self.pending)
        number = counts["received"] - counts["rate_limited"]
        self.queue.put_nowait((number, sample, size, self.clock_reset))
        self.clock_reset = ""

    def _write(self):
        writer = None
        while (item := self.queue.get()) is not None:
            number, sample, size, clock_reset = item
            dataset = self.owner.dataset
            counts = dataset.stats[self.sid]
            try:
                stamp = sample.source_ns
                if clock_reset and writer is not None:
                    dataset.event("clock_regression", self.sid, clock_reset)
                    writer.finish_part()
                    writer = None
                if writer is None:
                    part, directory = dataset.begin_part(self.binding, self.channel.endpoint)
                    writer = select_writer(self.binding.contract_id, directory, self.binding.options)
                location = writer.write_sample(sample.message, number, stamp or sample.unix_ns,
                                               steady_ns=sample.steady_ns)
                dataset.append_index(self.binding, part, directory, number, sample, location)
                counts["written"] += 1
            except Exception as exc:  # noqa: BLE001 - writer failures must not strand the queue
                counts["failed"] += 1
                self.owner.failed.set()
                if not self.error:
                    self.error = f"Saving sample {number}: {exc}"
            finally:
                with self.owner.gate:
                    self.pending -= size
                    self.owner.pending -= size
        if writer is not None:
            try:
                writer.finish_part()
            except Exception as exc:  # noqa: BLE001 - encoder and filesystem errors both invalidate the part
                self.error = f"Finalizing stream: {exc}"
                self.owner.failed.set()

    def close(self):
        with self.owner.gate:
            self.stopped.set()
        if self.channel is not None:
            for attempt in range(2):
                try:
                    self.channel.close()
                    break
                except Exception as exc:  # noqa: BLE001 - SDK close errors vary by transport
                    if attempt:
                        self.error = f"Closing channel: {exc}"
                        self.owner.failed.set()
        self.reader.join(timeout=5)
        if self.reader.is_alive():
            self.error = "Reader did not stop"
            self.owner.failed.set()
        self.queue.put(None)
        self.worker.join()


class Recorder:
    """Own the channels and bounded queues of a single recording process."""

    def __init__(self, atlas, *, queue_size=128, stream_bytes=64 << 20, total_bytes=512 << 20):
        self.atlas = atlas
        self.consumer_id = f"record/{uuid4().hex}"
        self.streams = {}
        self.last_slots = {}
        self.queue_size = queue_size
        self.stream_bytes = stream_bytes
        self.total_bytes = total_bytes
        self.pending = 0
        self.failed = threading.Event()
        self.gate = threading.Lock()
        self.dataset = None
        self.stop_ns = 2**63 - 1

    def reconcile_streams(self, bindings, stall_seconds):
        desired = {b.stream_id: b for b in bindings}
        now = time.monotonic_ns()
        for sid, stream in list(self.streams.items()):
            stalled = not stream.static and now - stream.last_ns > stall_seconds * 1e9
            if not (stream.error or stalled or desired.get(sid) != stream.binding):
                continue
            stream.close()
            del self.streams[sid]
            reason = stream.error or ("No recent sample" if stalled else "Binding changed")
            self.dataset.event("disconnected", sid, reason, problem=stream.binding.required)
        for sid, binding in desired.items():
            if sid not in self.streams:
                if self.dataset:
                    self.dataset.event("connecting", sid)
                self.streams[sid] = _Stream(self, binding)

    def start(self, dataset, duration):
        with self.gate:
            dataset.start()
            self.dataset = dataset
            if duration is not None:
                self.stop_ns = dataset.start_ns + round(duration * 1e9)
            # A latched transform can arrive once, before the other streams are ready.
            for stream in self.streams.values():
                if stream.calibration is not None:
                    stream._enqueue(stream.calibration)
                    stream.calibration = None

    def stop_streams(self):
        with self.gate:
            self.stop_ns = min(self.stop_ns, time.monotonic_ns())
        for stream in self.streams.values():
            stream.close()
            if self.dataset and (stream.error or not stream.ready):
                self.dataset.event("stream_unavailable", stream.sid, stream.error or "No sample",
                                   problem=stream.binding.required or self.failed.is_set())
        self.streams.clear()
