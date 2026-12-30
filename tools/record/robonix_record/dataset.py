# SPDX-License-Identifier: MulanPSL-2.0
"""Write one portable session and read its cross-stream time index."""
from __future__ import annotations

import csv
import json
import threading
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml

from .writers import CALIBRATION

_FIELDS = (
    "stream_id", "part_id", "sample_id", "start_ns", "end_ns", "basis",
    "source_ns", "domain_id", "received_ns", "frame_id", "sequence",
    "path", "row", "offset", "length", "video_frame", "video_pts_us",
)


def _publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    tmp.replace(path)


class Dataset:
    """The final manifest is the commit point for a verified session."""

    def __init__(self, root: Path, robot_id: str, skipped: list[dict], *, rtdl=None):
        self.root = root
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.lock = threading.Lock()
        self.streams = {}
        self.skipped = skipped
        self.stats = {}
        self.problems = []
        self.problem_count = 0
        self.index_path = root / "time_index.csv"
        self.index = self.index_path.open("x", newline="", encoding="utf-8", buffering=1)
        self.rows = csv.DictWriter(self.index, fieldnames=_FIELDS)
        self.rows.writeheader()
        self.events = (root / "recording_events.jsonl").open("x", encoding="utf-8", buffering=1)
        self.meta = {"robot_id": robot_id, "time_basis": "receive"}
        self.rtdl_qc = rtdl.qc if rtdl else None
        if rtdl:
            self.meta.update(rtdl_plans="task/rtdl_plans.jsonl", rtdl_events="task/rtdl_events.jsonl")

    def start(self):
        self.start_ns = time.monotonic_ns()
        self.meta.update(start_unix_ns=time.time_ns(), start_monotonic_ns=self.start_ns)
        _publish(self.root / "meta.yaml", self.meta)

    def event(self, kind, stream_id="", detail="", *, problem=False, elapsed_ns=None):
        with self.lock:
            item = {"event": kind, "stream_id": stream_id, "detail": str(detail),
                    "elapsed_ns": time.monotonic_ns() - self.start_ns if elapsed_ns is None else elapsed_ns}
            if problem:
                self.problem_count += 1
                if len(self.problems) < 50:
                    self.problems.append(item)
            self.events.write(json.dumps(item, ensure_ascii=False) + "\n")

    def begin_part(self, binding, endpoint):
        sid = binding.stream_id
        if not sid or Path(sid).name != sid or sid in (".", ".."):
            raise ValueError(f"Invalid stream ID: {sid!r}")
        with self.lock:
            parts = self.streams.setdefault(sid, [])
            part_id = len(parts)
            if part_id >= 1000:
                raise RuntimeError(f"Too many reconnects or clock resets on {sid}")
            category = "calibration" if binding.contract_id in CALIBRATION else "streams"
            relative = Path(category, sid, f"part_{part_id:03d}")
            directory = self.root / relative
            directory.mkdir(parents=True)
            parts.append({**asdict(binding), "part_id": part_id, "path": str(relative),
                          "endpoint": endpoint})
            _publish(self.root / "streams.yaml", {"streams": self.streams, "skipped": self.skipped})
        return part_id, directory

    def append_index(self, binding, part_id, directory, sample_id, sample, location):
        start = max(0, sample.steady_ns - self.start_ns)
        duration = location.get("duration_ns")
        row = {
            "stream_id": binding.stream_id, "part_id": part_id, "sample_id": sample_id,
            "start_ns": start, "end_ns": start + duration if duration else None,
            "basis": "receive", "source_ns": sample.source_ns, "received_ns": sample.unix_ns,
            "domain_id": (binding.time_descriptor or {}).get("domain_id", ""),
            "frame_id": getattr(getattr(sample.message, "header", None), "frame_id", ""),
            "sequence": getattr(sample.message, "sequence", None),
            "path": str((directory / location["path"]).relative_to(self.root)),
            "row": location.get("row"), "offset": location.get("offset"),
            "length": location.get("length"),
            "video_frame": location.get("video_frame"), "video_pts_us": location.get("video_pts_us"),
        }
        with self.lock:
            self.rows.writerow(row)

    def finalize_session(self, stop_ns):
        self.index.close()
        indexed = Counter()
        with self.index_path.open(encoding="utf-8", newline="") as src:
            for row in csv.DictReader(src):
                path = self.root / row["path"]
                if not path.is_file() or not path.stat().st_size:
                    self.event("missing_file", row["stream_id"], row["path"], problem=True)
                    break
                indexed[row["stream_id"]] += 1
        for sid, counts in self.stats.items():
            if counts["received"] != sum(counts[k] for k in ("written", "rate_limited", "failed", "dropped")):
                self.event("count_mismatch", sid, problem=True)
            if counts["sequence_gaps"]:
                self.event("sequence_gap", sid, counts["first_sequence_gap"], problem=True,
                           elapsed_ns=counts["first_sequence_gap_ns"])
            if indexed[sid] != counts["written"]:
                self.event("index_mismatch", sid, problem=True)
            if counts["dropped"]:
                self.event("queue_overflow", sid, counts["dropped"], problem=True)
            if counts["failed"] or not counts["written"]:
                self.event("incomplete_stream", sid, dict(counts), problem=True)
        self.events.close()
        complete = bool(indexed) and not self.problems
        qc = {"complete": complete, "streams": self.stats, "problems": self.problems,
              "problem_count": self.problem_count,
              "duration_ns": stop_ns - self.start_ns, "samples": sum(indexed.values())}
        if self.rtdl_qc is not None:
            qc["rtdl"] = self.rtdl_qc
        (self.root / "qc.json").write_text(json.dumps(qc, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        if complete:
            _publish(self.root / "dataset_manifest.yaml", {
                "version": 1, **self.meta, "duration_ns": qc["duration_ns"],
                "samples": qc["samples"], "streams": "streams.yaml", "time_index": "time_index.csv",
                "events": "recording_events.jsonl", "quality": "qc.json",
            })
        return qc


def read_window(root: Path, start_ns: int, end_ns: int, *, domain_id: str | None = None):
    """Return samples in [start, end), including audio overlapping either boundary.

    The default clock is session-relative receive time. Passing a domain selects
    original timestamps in that clock only, without guessing clock offsets.
    """
    if end_ns <= start_ns:
        raise ValueError("The end of the window must follow the start")
    if not (root / "dataset_manifest.yaml").is_file():
        raise ValueError("No complete dataset manifest")
    streams = yaml.safe_load((root / "streams.yaml").read_text(encoding="utf-8"))["streams"]
    selected = []
    calibrations = defaultdict(list)
    with (root / "time_index.csv").open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            at = int(row["start_ns"])
            duration = int(row["end_ns"]) - at if row["end_ns"] else 0
            part = streams[row["stream_id"]][int(row["part_id"])]
            camera = (part["provider_id"], part["registration_id"])
            kind = part["contract_id"].rsplit("/", 1)[-1]
            if part["contract_id"] in CALIBRATION:
                versions = calibrations[camera, kind]
                if not versions or versions[-1][1] != row["path"]:
                    versions.append((at, row["path"]))
            if domain_id is not None:
                if not domain_id or row["domain_id"] != domain_id or not row["source_ns"]:
                    continue
                at = int(row["source_ns"])
            if at >= end_ns or (at < start_ns and at + duration <= start_ns):
                continue
            if duration:
                row["clip_start_ns"] = max(0, start_ns - at)
                row["clip_end_ns"] = min(duration, end_ns - at)
            selected.append((at, row, camera if kind in ("rgb", "depth") else None))
    # Device stamps may repeat after a reset. Calibration validity follows
    # reception order within one registration, even for a source-time query.
    for _, row, camera in selected:
        if camera:
            for kind in ("intrinsics", "extrinsics"):
                versions = calibrations[camera, kind]
                index = bisect_right(versions, int(row["start_ns"]), key=lambda item: item[0])
                if index:
                    row[kind] = versions[index - 1][1]
    selected.sort(key=lambda item: (item[0], item[1]["stream_id"], int(item[1]["sample_id"])))
    return [row for _, row, _ in selected]
