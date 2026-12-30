# SPDX-License-Identifier: MulanPSL-2.0
"""Run the recorder beside an existing Robonix deployment."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import grpc
import yaml
from robonix_api.ros import RosBackend

from .dataset import Dataset, read_window
from .discovery import discover_streams, resolve_body
from .streams import Recorder


def _prepare_ros(bindings):
    if not any(b.transport == "ros2" for b in bindings):
        return
    try:
        import rclpy
        from rclpy.signals import SignalHandlerOptions
    except ImportError:
        # Let preflight handle missing optional ROS subscriptions alongside gRPC.
        return
    if not rclpy.ok():
        # The CLI must drain and close channels before Ctrl+C shuts down ROS.
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)


def _preflight(recorder, timeout, stopped):
    deadline = time.monotonic() + timeout
    streams = list(recorder.streams.values())
    while not all(s.ready or s.error for s in streams):
        if time.monotonic() >= deadline or stopped():
            break
        time.sleep(0.02)
    failures = []
    for stream in streams:
        reason = stream.error or ("" if stream.ready else "First sample timed out")
        hz = stream.binding.options.get("max_hz")
        limit = f" (max {hz} Hz)" if hz else ""
        print(f"{stream.sid}: {reason or 'ready'}{limit}", file=sys.stderr)
        if reason and stream.binding.required:
            failures.append(stream.sid)
    if failures:
        raise RuntimeError(f"Required streams unavailable: {', '.join(failures)}")
    if stopped():
        raise InterruptedError("Stopped before recording")
    if not any(s.ready and not s.error for s in streams):
        raise RuntimeError("No selected stream delivered a valid sample")


def run_session(atlas, args, config, stopped):
    body = resolve_body(atlas, args.manifest, config)
    bindings, skipped = discover_streams(atlas, body, config)
    for item in skipped:
        print(f"Skipped: {item}", file=sys.stderr)
    if any(item.get("required") for item in skipped):
        raise RuntimeError("A required stream is missing from the active deployment")
    recorder = Recorder(atlas, queue_size=args.queue_size, stream_bytes=args.queue_mib << 20,
                        total_bytes=args.total_mib << 20)
    dataset = None
    rtdl = None
    try:
        _prepare_ros(bindings)
        recorder.reconcile_streams(bindings, args.stall_timeout)
        _preflight(recorder, args.startup_timeout, stopped)
        if args.rtdl_socket:
            from .rtdl import RtdlCapture

            rtdl = RtdlCapture(args.rtdl_socket, args.startup_timeout)
        if args.preflight:
            return {"robot_id": body["robot_id"], "ready": [
                s.sid for s in recorder.streams.values() if s.ready and not s.error
            ], "skipped": skipped}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        reserve = args.min_free_mib << 20
        if shutil.disk_usage(args.output.parent).free < reserve:
            raise RuntimeError("Not enough free space to start recording")
        dataset = Dataset(args.output, body["robot_id"], skipped, rtdl=rtdl)
        recorder.start(dataset, args.duration)
        if rtdl:
            rtdl.start(dataset, recorder.stop_ns)
        print(f"Recording {body['robot_id']} into {args.output}", file=sys.stderr, flush=True)
        refresh_at = time.monotonic() + args.refresh
        check_space_at = time.monotonic() + 1
        while not recorder.failed.is_set() and not (rtdl and rtdl.error):
            remaining = (recorder.stop_ns - time.monotonic_ns()) / 1e9
            if remaining <= 0 or stopped():
                break
            time.sleep(min(0.1, remaining))
            if stopped() or time.monotonic_ns() >= recorder.stop_ns:
                break
            now = time.monotonic()
            if now >= check_space_at:
                if shutil.disk_usage(dataset.root).free < reserve + recorder.pending:
                    dataset.event("low_disk_space", problem=True)
                    break
                check_space_at = now + 1
            if now < refresh_at:
                continue
            refresh_at = time.monotonic() + args.refresh
            try:
                bindings, skipped = discover_streams(atlas, body, config)
            except (grpc.RpcError, TimeoutError) as exc:
                dataset.event("discovery_error", detail=exc)
                continue
            if time.monotonic_ns() < recorder.stop_ns and not stopped():
                _prepare_ros(bindings)
                recorder.reconcile_streams(bindings, args.stall_timeout)
    finally:
        try:
            if rtdl:
                rtdl.close()
            # Detach this CLI's ROS node before destroying its subscriptions.
            # The SDK owns the spin thread and shuts its executor down last.
            if any(s.ready and s.binding.transport == "ros2" for s in recorder.streams.values()):
                node = RosBackend.get().node
                executor = node.executor
                if executor is not None:
                    executor.remove_node(node)
        finally:
            recorder.stop_streams()
    if recorder.failed.is_set():
        dataset.event("recording_failed", problem=True)
    for binding in bindings:
        if binding.required and binding.stream_id not in dataset.stats:
            dataset.event("no_recorded_samples", binding.stream_id, problem=True)
    return dataset.finalize_session(recorder.stop_ns)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Create this new session directory")
    mode.add_argument("--preflight", action="store_true", help="Check streams without writing data")
    mode.add_argument("--read", type=Path, help="Query a completed session, returning index rows as JSON")
    parser.add_argument("--start-ns", type=int, default=0, help="Inclusive elapsed nanoseconds for --read")
    parser.add_argument("--end-ns", type=int, default=2**63 - 1, help="Exclusive end for --read")
    parser.add_argument("--domain-id", help="Read by source timestamp in this clock domain")
    parser.add_argument("--manifest", type=Path, help="Deployment robonix_manifest.yaml")
    parser.add_argument("--config", type=Path, help="Optional recorder YAML with stream selection")
    parser.add_argument("--rtdl-socket", type=Path, metavar="PATH",
                        help="Record RTDL plans and execution events from Pilot's Unix socket")
    parser.add_argument("--duration", type=float, help="Seconds to record after preflight (default: until stopped)")
    parser.add_argument("--startup-timeout", type=float, default=10, help="First sample timeout in seconds")
    parser.add_argument("--refresh", type=float, default=2, help="Atlas refresh interval in seconds")
    parser.add_argument("--stall-timeout", type=float, default=15, help="Reconnect silent streams after N seconds")
    parser.add_argument("--queue-size", type=int, default=128, help="Maximum queued samples per stream")
    parser.add_argument("--queue-mib", type=int, default=64, help="Payload budget per stream in MiB")
    parser.add_argument("--total-mib", type=int, default=512, help="Shared payload budget in MiB")
    parser.add_argument("--min-free-mib", type=int, default=256, help="Disk reserve in MiB (default: 256)")
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    for key, value in vars(args).items():
        if (key not in ("start_ns", "end_ns") and type(value) in (int, float)
                and (not math.isfinite(value) or value <= 0)):
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    if not args.read and not args.manifest:
        parser.error("--manifest is required for recording or preflight")
    if args.output and args.output.exists():
        parser.error("--output must be a new directory")
    try:
        if args.read:
            rows = read_window(args.read, args.start_ns, args.end_ns, domain_id=args.domain_id)
            print(json.dumps(rows, ensure_ascii=False))
            return 0
        from robonix_api import ATLAS
        from robonix_api.codegen import ensure_proto_gen

        ensure_proto_gen(Path(__file__).resolve().parents[1])
        config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config else {}
        if not isinstance(config, dict):
            raise TypeError("Recorder config must be a YAML mapping")
        stop_requested = False

        def request_stop(*_):
            # A Python signal handler can interrupt the main thread while it holds a lock.
            nonlocal stop_requested
            stop_requested = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, request_stop)
        try:
            result = run_session(ATLAS, args, config, lambda: stop_requested)
        finally:
            RosBackend.get().shutdown()
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result.get("complete", True) else 1
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        print(f"robonix-record: Invalid YAML{where}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError, grpc.RpcError) as exc:
        print(f"robonix-record: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
