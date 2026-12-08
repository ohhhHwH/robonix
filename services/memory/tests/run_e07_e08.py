# SPDX-License-Identifier: MulanPSL-2.0
"""Check object timeline differences (E07) and Scene Hook observations (E08).

From the checkout root, run each case once, then at full scale:

    python -B services/memory/tests/run_e07_e08.py --rounds 1
    python -B services/memory/tests/run_e07_e08.py --rounds 10

Use --experiment E07 or E08 to run one experiment. E08 requires NumPy,
Pillow and PyYAML. It posts to a loopback Scene Hook and reads back its local
graph and JPEGs. A matching observation skips at or below the time limit and
appends above it. Each invocation prints its new evidence directory.
"""

import argparse
import base64
import hashlib
import http.client
import http.server
import json
import math
import os
import subprocess
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SECOND = 1_000_000_000
T0 = 1_700_000_000 * SECOND
CHINA_TIME = timezone(timedelta(hours=8))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def e07():
    from memory_service.core.types import ObjectCoord
    from memory_service.storage.object_timeline import ObjectTimeline

    timeline = ObjectTimeline()
    rows = []

    def check(case, obj, kind, expected, actual):
        row = dict(case=case, obj_id=obj, check=kind, expected=expected,
                   actual=actual, passed=expected == actual)
        if kind == "diff" and expected["delta"] and actual["delta"]:
            row["absolute_error_m"] = {
                key: abs(actual["delta"][key] - value)
                for key, value in expected["delta"].items()
            }
        rows.append(row)

    def record(obj, nid, ts, x, y, z):
        timeline.record(obj, nid, ObjectCoord(obj_id=obj, label="fixture", x=x, y=y, z=z), ts)
        return dict(obj_id=obj, node_id=nid, timestamp=ts, label="fixture", x=x, y=y, z=z)

    def diff(case, obj, latest, previous=None, delta=None, kind="diff"):
        check(case, obj, kind, dict(obj_id=obj, latest=latest, previous=previous, delta=delta),
              timeline.diff(obj))

    def history(case, obj, snapshots):
        check(case, obj, "history", snapshots, timeline.history(obj, limit=0))
        check(case, obj, "history_limit_2", snapshots[:2], timeline.history(obj, limit=2))
        check(case, obj, "node_set", sorted(s["node_id"] for s in snapshots),
              sorted(timeline.nodes_for_obj_id(obj)))

    snapshots = {f"OBJ-{i:02d}": [] for i in range(1, 11)}
    for j in range(10):
        for i, (obj, entries) in enumerate(snapshots.items(), start=1):
            point = (2 * i + j * i / 16, i - j * i / 32, 0.5 + j * (-1)**i / 64)
            entry = record(obj, 100 * i + j, T0 + j * 1200 * SECOND, *point)
            if entries:
                delta = dict(dx=i / 16, dy=-i / 32, dz=(-1)**i / 64,
                             distance=round(math.sqrt(20 * i * i + 1) / 64, 6))
                diff("E07-002", obj, entry, entries[-1], delta)
            entries.append(entry)
    for obj, entries in snapshots.items():
        history("E07-002", obj, entries[::-1])

    a = record("late", 1, T0 + 10 * SECOND, 0, 0, 0)
    c = record("late", 3, T0 + 30 * SECOND, 3, 4, 12)
    b = record("late", 2, T0 + 20 * SECOND, 3, 4, 0)
    additional_inputs = {"E07-001": [a, c, b]}
    history("E07-001", "late", [c, b, a])
    diff("E07-001", "late", c, b, dict(dx=0, dy=0, dz=12, distance=12))

    history("E07-003", "unknown", [])
    diff("E07-003", "unknown", None, kind="insufficient_data")
    only = record("single", 4, T0, 0, 0, 0)
    additional_inputs["E07-003"] = [only]
    history("E07-003", "single", [only])
    diff("E07-003", "single", only, kind="insufficient_data")

    a = record("still", 5, T0, 1, 2, 3)
    b = record("still", 6, T0 + SECOND, 1, 2, 3)
    additional_inputs["E07-004"] = [a, b]
    history("E07-004", "still", [b, a])
    diff("E07-004", "still", b, a, dict(dx=0, dy=0, dz=0, distance=0))
    return snapshots, additional_inputs, rows


def e08(out, rounds):
    from PIL import Image

    initial = out / "bootstrap"
    os.environ.update(AGENT_MEMORY_DIR=str(initial / "graph"),
                      SCRIBE_LOG_DIR=str(out / "logs"), MEMORY_LOG_LEVEL="INFO",
                      MEMGRAPH_KEEP_DATA="1", MEMGRAPH_ENABLE_EMBEDDING="0",
                      MEMGRAPH_LLM_BASE_URL="http://127.0.0.1:1/v1",
                      MEM_VLM_BASE_URL="http://127.0.0.1:1/v1")
    # Keep all storage local and leave generated MCP types out of this HTTP run.
    sys.modules.update(pymongo=None, pymilvus=None, std_msgs_mcp=None)
    from memory_service.storage import bge_embedder, image_store, ptdl_store, translator

    server = None
    handler_thread = None

    class LoopbackServer(http.server.HTTPServer):
        def __init__(self, address, handler):
            nonlocal server
            super().__init__(("127.0.0.1", 0), handler)
            server = self

        def serve_forever(self, *args, **kwargs):
            nonlocal handler_thread
            handler_thread = threading.current_thread()
            super().serve_forever(*args, **kwargs)

    try:
        with (patch.object(http.server, "HTTPServer", LoopbackServer),
              patch.object(image_store, "_DEFAULT_IMAGE_ROOT", str(initial / "data" / "images")),
              patch.object(image_store, "_MAX_IMAGES_PER_NODE", 10),
              patch.object(ptdl_store, "_DEFAULT_PTDL_PATH", str(initial / "plans.json")),
              patch.object(bge_embedder.BgeEmbedder, "_try_load", return_value=None),
              patch.object(translator.Translator, "_try_load", return_value=None)):
            from memory_service import service
            from memory_service.core import remember

            if server is None:
                raise RuntimeError("Scene Hook did not open a loopback HTTP listener")
            clock = SimpleNamespace(time=time.time, now=T0)
            clock.time_ns = lambda: clock.now
            with patch.object(service, "time", clock), patch.object(remember, "time", clock):
                return run_hook_cases(service, Image, server.server_port, clock, out, rounds)

    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            if handler_thread is not None:
                handler_thread.join(timeout=5)


def read_state(case_dir):
    graph = case_dir / "graph" / "graph_store.json"
    persisted = json.loads(graph.read_text(encoding="utf-8")) if graph.exists() else {"nodes": []}
    state, refs = {}, {}
    for node in persisted["nodes"]:
        nid = node["node_id"]
        first = node["spatial_data"]["objects"][0]
        refs[nid] = [Path(ref).as_posix() for ref in node["image_refs"]]
        hashes = []
        for ref in refs[nid]:
            path = case_dir / ref
            owner = case_dir / "data" / "images" / str(nid)
            digest = None
            if path.parent == owner and path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes.append(digest)
        state[nid] = dict(timestamp=node["timestamp"], frame_ts=node["frame_ts"],
                          position=[first[axis] for axis in "xyz"], label=first["label"],
                          obj_id=first["obj_id"], hashes=hashes)
    disk = sorted(path.relative_to(case_dir).as_posix()
                  for path in (case_dir / "data" / "images").glob("*/*") if path.is_file())
    disk_matches = disk == sorted(ref for paths in refs.values() for ref in paths)
    return state, refs, persisted, disk_matches


def run_hook_round(service, port, clock, frames, out, case, repeat, steps, rows):
    from memory_service.storage import text_index

    case_dir = out / "cases" / case / f"{repeat:02d}"
    service._graph = service.GraphStore(data_dir=str(case_dir / "graph"))
    service._tags = service.TagIndex()
    service._vectors = service.VectorStore(embedding_enabled=False)
    service._images = service.ImageStore(image_root=str(case_dir / "data" / "images"))
    service._timeline = service.ObjectTimeline()
    service._remember_pipe = service.RememberPipeline(
        service._graph, service._tags, service._vectors, service._images,
        object_timeline=service._timeline,
    )
    with patch.object(text_index, "get_text_index", return_value=text_index.TextIndex(
            str(case_dir / "graph" / "text_index.txt"))):
        n0 = None
        expected_nodes = {}
        for step, (offset, label, coords, frame, action) in enumerate(steps):
            clock.now = T0 + offset
            current = clock.time_ns()
            obj_id = "obj." + label
            x, y, z = coords
            digest = frames[frame]["sha256"]
            row = dict(case=case, repeat=repeat, step=step, label=label, position=coords,
                       grid_key=[label, round(x), round(y)], input_frame=frame, input_sha256=digest,
                       compare_now_ts=current, expected_action=action, passed=False,
                       evidence_path=case_dir.relative_to(out).as_posix())
            rows.append(row)
            before, old_refs, old_graph, _ = read_state(case_dir)
            payload = dict(
                log_record=dict(ts=current, level="Info", tag="observe", msg=f"observe {label}"),
                spatial=dict(origin="local", objects=[dict(obj_id=obj_id, label=label, x=x, y=y, z=z)]),
                image_base64=frames[frame]["encoded"],
                kv={"frame_ts": json.dumps([current])},
            )
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("POST", "/remember", body=json.dumps(payload),
                             headers={"Content-Type": "application/json"})
                response = conn.getresponse()
                status, reply = response.status, json.loads(response.read())
            finally:
                conn.close()
            actual, refs, graph, disk_matches = read_state(case_dir)
            nid = reply.get("node_id")
            if step == 0:
                n0 = nid
            node = actual.get(nid, {})
            count_delta = len(actual) - len(before)
            if status != 200 or nid not in actual:
                decision = "error"
            elif count_delta == 1 and nid not in before:
                decision = "create"
            elif (nid == n0 and nid in old_refs and count_delta == 0
                  and len(refs[nid]) == len(old_refs[nid]) + 1
                  and refs[nid][:-1] == old_refs[nid]):
                decision = "append"
            elif nid == n0 and graph == old_graph and actual == before:
                decision = "skip"
            else:
                decision = "unexpected"

            if action == "create":
                expected_nodes[nid] = dict(timestamp=current, frame_ts=[current],
                                           position=list(coords), label=label, obj_id=obj_id,
                                           hashes=[digest])
            elif action == "append":
                expected_nodes[n0]["timestamp"] = current
                expected_nodes[n0]["frame_ts"].append(current)
                expected_nodes[n0]["hashes"].append(digest)
            matched = step > 0 and action != "create"
            ref_ts = before.get(n0, {}).get("timestamp") if matched else None
            retained = digest in node.get("hashes", [])
            passed = (decision == action and disk_matches and actual == expected_nodes
                      and retained == (action != "skip"))
            row.update(
                compare_ref_ts=ref_ts, graph_unchanged=graph == old_graph,
                effective_delta_ns=current - ref_ts if ref_ts is not None else None,
                actual_action=decision, node_id=nid,
                node_count_delta=count_delta, response=reply, http_status=status,
                readback_input_frame=retained, disk_refs_match=disk_matches, image_refs=refs,
                expected=deepcopy(expected_nodes), actual=actual, passed=passed,
            )


def run_hook_cases(service, image, port, clock, out, rounds):
    threshold = service.SHOT_MIN_INTERVAL_NS
    if threshold < 4:
        raise ValueError("Use a shot interval of at least 4 ns for distinct boundary cases")
    frame_dir = out / "frames"
    frame_dir.mkdir()
    frames = {}
    for name, color in (("FA", "red"), ("FB", "green"), ("FC", "blue")):
        frame = BytesIO()
        image.new("RGB", (24, 24), color).save(frame, format="JPEG")
        data = frame.getvalue()
        with image.open(BytesIO(data)) as decoded:
            decoded.load()
        (frame_dir / f"{name}.jpg").write_bytes(data)
        frames[name] = dict(encoded=base64.b64encode(data).decode("ascii"),
                            sha256=hashlib.sha256(data).hexdigest())
    write_json(out / "frame_hashes.json", {name: value["sha256"] for name, value in frames.items()})

    p, near, far = (1, 2, 0), (1.25, 2.25, 0), (3, 2, 0)
    mid, over = threshold // 2, threshold + 1
    cases = {
        1: [(1, "cup", p, "FB", "skip")],
        2: [(mid, "cup", p, "FB", "skip")],
        3: [(threshold - 1, "cup", p, "FB", "skip")],
        4: [(threshold, "cup", p, "FB", "skip")],
        5: [(over, "cup", p, "FB", "append")],
        6: [(mid, "bottle", p, "FB", "create")],
        7: [(mid, "cup", far, "FB", "create")],
        8: [(mid, "cup", near, "FB", "skip")],
        9: [(mid, "cup", p, "FB", "skip"), (over, "cup", p, "FC", "append")],
        10: [(over, "cup", p, "FB", "append"), (over + mid, "cup", p, "FC", "skip")],
    }

    rows = []
    for number, followups in cases.items():
        case = f"E08-{number:03d}"
        steps = [(0, "cup", p, "FA", "create"), *followups]
        for repeat in range(1, rounds + 1):
            try:
                run_hook_round(service, port, clock, frames, out, case, repeat, steps, rows)
            except Exception as error:
                write_json(out / "e08.partial.json", dict(case=case, repeat=repeat, error=str(error), checks=rows))
                raise
    return threshold, rows


def main():
    parser = argparse.ArgumentParser(description="Run the Robonix E07/E08 memory tests.")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--experiment", choices=("E07", "E08", "both"), default="both")
    parser.add_argument("--rounds", type=int, default=10, help="E08 repetitions per case")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    repo = args.repo.resolve()
    if not (repo / "services/memory/memory_service/service.py").is_file():
        parser.error("--repo must point to the Robonix checkout")
    sys.path[:0] = [str(repo / "services/memory"), str(repo / "pylib/robonix-api")]
    sys.dont_write_bytecode = True
    date = datetime.now(CHINA_TIME)
    run_id = date.strftime("%Y%m%d-%H%M%S-%f")
    out = (args.out or repo / ".robonix" / "e07-e08" / "results" / run_id).resolve()
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(run_id=run_id, branch=git(repo, "branch", "--show-current"),
                   commit=git(repo, "rev-parse", "HEAD"),
                   worktree=git(repo, "status", "--short", "--", "services/memory", "pylib/robonix-api"),
                   python=sys.version.split()[0],
                   started_at=date.isoformat(), coordinate_frame="local", coordinate_unit="m")
    print(f"Output: {out}", flush=True)
    passed = []
    if args.experiment in ("both", "E07"):
        data, additional_inputs, rows = e07()
        write_json(out / "e07.json", dict(inputs=data, additional_inputs=additional_inputs, checks=rows))
        diffs = [r for r in rows if r["case"] == "E07-002" and r["check"] == "diff"]
        summary["e07"] = dict(objects=len(data), snapshots=sum(map(len, data.values())),
                              main_diffs=len(diffs), main_diffs_passed=sum(r["passed"] for r in diffs),
                              checks=len(rows), passed=sum(r["passed"] for r in rows))
        passed.append(len(rows) == 136 and len(diffs) == 90 and all(r["passed"] for r in rows))
    if args.experiment in ("both", "E08"):
        summary["dependencies"] = {name: version(name) for name in ("numpy", "Pillow", "PyYAML")}
        threshold, rows = e08(out, args.rounds)
        write_json(out / "e08.json", rows)
        followups = [row for row in rows if row["step"] != 0]
        required = [row for row in followups if row["expected_action"] != "skip"]
        grouped = {(row["case"], row["repeat"]) for row in rows}
        failed = {(row["case"], row["repeat"]) for row in rows if not row["passed"]}
        summary["e08"] = dict(
            threshold_ns=threshold, rounds=len(grouped), rounds_passed=len(grouped - failed),
            observations=len(followups), decisions_correct=sum(
                row["expected_action"] == row["actual_action"] for row in followups
            ), actions={action: sum(row["actual_action"] == action for row in followups)
                        for action in ("skip", "append", "create")},
            required_followup_frames=len(required),
            followup_frames_readback=sum(row["readback_input_frame"] for row in required),
            baseline_frames_readback=sum(row["readback_input_frame"] for row in rows if row["step"] == 0),
        )
        passed.append(len(grouped) == 10 * args.rounds and len(followups) == 12 * args.rounds and not failed)
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
