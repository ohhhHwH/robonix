# SPDX-License-Identifier: MulanPSL-2.0
"""Record Pilot's RTDL plans and execution events on the sensor clock."""
from __future__ import annotations

import json
import re
import socket
import threading
import time

from pilot_pb2 import PilotEvent
from robonix_api.channel_grpc import raw_response

_KINDS = {1: "plan", 2: "batch_result", 3: "status", 4: "final_text", 5: "node_state", 6: "task_state"}
_CREDENTIAL = re.compile(
    r"(?:token|secret|password|passwd|passphrase|(?:api|access|private|secret)[_-]?key|"
    r"authorization|credentials?|cookie|^auth)$", re.IGNORECASE)


def _unique_object(pairs):
    # A later duplicate can hide a credential from the parsed object.
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Ambiguous JSON object")
    return fields


def _redact(value):
    if isinstance(value, dict):
        return {key: "[REDACTED]" if _CREDENTIAL.search(key) else _redact(item)
                for key, item in value.items() if key != "auth_session_token"}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    # Calls and results can contain JSON encoded inside a protobuf string.
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            data = json.loads(value, object_pairs_hook=_unique_object)
        except json.JSONDecodeError:
            return value
        except ValueError:
            return "[REDACTED]"
        clean = _redact(data)
        if clean != data:
            return json.dumps(clean, ensure_ascii=False)
    return value


class RtdlCapture:
    """Subscribe before the recorder announces readiness and drain before publishing."""

    def __init__(self, path, timeout):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.source = self.socket.makefile("rb")
        self.reader = None
        self.stopped = threading.Event()
        self.error = ""
        self.turns = {}
        self.awaiting_reply = set()
        self.open_plans = {}
        self.qc = {"plans": 0, "events": 0, "unmatched_events": 0, "open_plans": []}
        try:
            self.socket.settimeout(timeout)
            self.socket.connect(str(path))
            if self.source.read(4) != bytes(4):
                raise RuntimeError("Pilot did not acknowledge the RTDL subscription")
            self.socket.settimeout(None)
        except Exception:
            self.close()
            raise

    def start(self, dataset, stop_ns):
        self.dataset = dataset
        self.reader = threading.Thread(target=self._record, args=(stop_ns,), name="record:RTDL")
        self.reader.start()

    def close(self):
        if self.reader:
            # A read shutdown drains queued bytes and then unblocks an idle reader.
            self.stopped.set()
            self.socket.shutdown(socket.SHUT_RD)
            self.reader.join()
        self.source.close()
        self.socket.close()
        if self.error:
            self.qc["error"] = self.error
            self.dataset.event("rtdl_error", detail=self.error, problem=True)
        if self.open_plans:
            self.qc["open_plans"] = [{"session_id": sid, "plan_id": pid} for sid, pid in self.open_plans]
            self.dataset.event("rtdl_incomplete", detail=f"{len(self.open_plans)} missing batch results",
                               problem=True)
        if self.awaiting_reply:
            self.qc["open_turns"] = [{"session_id": sid, "turn_id": turn}
                                     for sid, turn in sorted(self.awaiting_reply)]
            self.dataset.event("rtdl_incomplete", detail=f"{len(self.awaiting_reply)} unfinished turns",
                               problem=True)
        if self.qc["unmatched_events"]:
            self.dataset.event("rtdl_missing_plan", detail=self.qc["unmatched_events"], problem=True)

    def _events(self, stop_ns):
        while header := self.source.read(4):
            size = int.from_bytes(header, "big")
            if len(header) != 4 or not 0 < size <= 64 << 20:
                raise ValueError("Invalid RTDL event length")
            data = self.source.read(size)
            received_ns = time.monotonic_ns()
            if len(data) != size:
                raise ValueError("Truncated RTDL event")
            if received_ns >= stop_ns:
                return
            event = PilotEvent.FromString(data)
            if event.event_kind:
                yield event, received_ns - self.dataset.start_ns
        if not self.stopped.is_set() and time.monotonic_ns() < stop_ns:
            raise EOFError("Pilot disconnected")

    def _record(self, stop_ns):
        try:
            root = self.dataset.root
            (root / "task").mkdir()
            with (
                (root / self.dataset.meta["rtdl_plans"]).open("x", encoding="utf-8", buffering=1) as plans,
                (root / self.dataset.meta["rtdl_events"]).open("x", encoding="utf-8", buffering=1) as events,
            ):
                for event, start_ns in self._events(stop_ns):
                    row = self._row(event, start_ns)
                    is_plan = event.event_kind == 1
                    (plans if is_plan else events).write(json.dumps(row, ensure_ascii=False) + "\n")
                    self.qc["plans" if is_plan else "events"] += 1
        except Exception as exc:  # noqa: BLE001 - decoding and disk failures both invalidate the session
            self.error = str(exc) or type(exc).__name__

    def _turn(self, sid, kind, body):
        if kind == "status" and body.message.startswith("turn_id="):
            self.turns[sid] = body.message.removeprefix("turn_id=")
        turn = self.turns.get(sid)
        terminal = kind == "status" and body.state in (1, 2)
        if terminal:
            self.turns.pop(sid, None)
        # A reply can end the interaction while the supervisor still owns running trees.
        if terminal or kind == "final_text":
            self.awaiting_reply.discard((sid, turn))
        elif turn and (kind == "plan" or (kind == "status" and body.state == 0)):
            self.awaiting_reply.add((sid, turn))
        return turn

    def _row(self, event, start_ns):
        kind = _KINDS.get(event.event_kind)
        if not kind or (kind != "final_text" and not event.HasField(kind)):
            raise ValueError(f"Invalid Pilot event kind or payload: {event.event_kind}")
        body = getattr(event, kind)
        sid = event.session_id or getattr(body, "session_id", "")
        turn = self._turn(sid, kind, body)
        row = {"start_ns": start_ns, "session_id": sid}
        if kind in ("plan", "node_state", "batch_result"):
            key = sid, body.plan_id
            row["plan_id"] = body.plan_id
            if kind == "plan":
                self.open_plans[key] = turn
            else:
                # A tree can outlive its turn, even while later turns submit more trees.
                if key not in self.open_plans:
                    self.qc["unmatched_events"] += 1
                turn = self.open_plans.get(key)
                if kind == "batch_result":
                    self.open_plans.pop(key, None)
        if turn:
            row["turn_id"] = turn
        if max(len(self.turns), len(self.awaiting_reply)) + len(self.open_plans) > 4096:
            raise ValueError("Too many concurrent RTDL plans or turns")
        payload = _redact(body if kind == "final_text" else raw_response(body))
        if kind == "plan":
            return {**payload, **row}
        return {**row, "event": kind, "event_kind": event.event_kind, kind: payload}
