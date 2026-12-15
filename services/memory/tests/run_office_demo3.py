# SPDX-License-Identifier: MulanPSL-2.0
"""Run one office.wbt failure-memory test arm on a prepared deployment."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from office_demo34_report import align_objects, rows
from run_office_demo34 import compact, objects

START = (0.962, -4.801)
BLOCKED = (0.770, 2.650)
WEST = (-2.513, 2.685)
GOAL = (-3.969, 5.331)
MAP = "robonix/service/map"
NAV = "robonix/service/navigation/navigate"
MEM = "robonix/service/memory/mem_search"
EXPLORE = "robonix/skill/explore/explore"
TARGET = "从办公室出生点到入口旁的室内等候点 G，停稳并面向门"
FIXTURE = "fixture-office-wall-a"
BOOTSTRAP = "office-demo3-alpha"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


async def call(provider, contract, args):
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from robonix_api import ATLAS

    with ATLAS.connect_capability(consumer_id="office-demo3-test",
                                  provider_id=provider, contract_id=contract,
                                  transport="mcp") as edge:
        address = edge.endpoint
        if "://" not in address:
            address = "http://" + address
        if urlsplit(address).path in ("", "/"):
            address = address.rstrip("/") + "/mcp"
        async with httpx.AsyncClient(trust_env=False, timeout=25) as client:
            async with streamable_http_client(address, http_client=client) as streams:
                async with ClientSession(*streams[:2]) as session:
                    await session.initialize()
                    reply = await session.call_tool(contract.rsplit("/", 1)[-1], args)
                    if reply.isError:
                        raise RuntimeError(str(reply.content)[:800])
                    return reply.structuredContent or json.loads(reply.content[0].text)


def frame(evidence):
    align_objects(evidence, [])
    path = evidence / "coordinates.json"
    if not path.exists():
        raise RuntimeError("No synchronized map/world pose samples")
    return json.loads(path.read_text())


def goal(xy, yaw, transform):
    x0, y0 = transform["map_origin_world"]
    offset = math.radians(transform["rotation_deg"])
    cs, sn = math.cos(offset), math.sin(offset)
    x, y = xy[0] - x0, xy[1] - y0
    return {
        "header": {"frame_id": "map"},
        "pose": {
            "position": {"x": cs * x + sn * y, "y": -sn * x + cs * y, "z": 0},
            "orientation": {"x": 0, "y": 0, "z": math.sin((yaw - offset) / 2),
                            "w": math.cos((yaw - offset) / 2)},
        },
    }


def check_position(evidence):
    samples = [r for r in rows(evidence / "observation.jsonl") if r["kind"] == "pose"]
    if not samples or time.time() - samples[-1]["time"] > 3:
        raise RuntimeError("No fresh Webots ground-truth pose")
    return samples[-1]


def frozen_frame(evidence):
    data = json.loads((evidence / "preflight.json").read_text())
    if not data.get("ready"):
        raise RuntimeError("Map preflight did not pass")
    return {"rotation_deg": data["map_to_world_yaw_deg"],
            "map_origin_world": data["map_origin_world"]}


def at_start(pose):
    angle = math.remainder(pose["yaw"] - math.radians(-45), math.tau)
    return math.dist(START, (pose["x"], pose["y"])) <= .35 and abs(angle) <= math.radians(20)


async def return_to_start(evidence):
    current = check_position(evidence)
    if at_start(current):
        return {"already_at_start": current}
    target = goal(START, math.radians(-45), frozen_frame(evidence))
    reply = await call("nav2", NAV, {"goal": target})
    run = next((obj["run_id"] for obj in objects(reply) if obj.get("run_id")), None)
    if not run:
        raise RuntimeError(f"Return to start was not accepted: {reply}")
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        status = await call("nav2", NAV + "/status", {"run_id": run})
        state = next((obj["state"] for obj in objects(status) if obj.get("state")), "")
        if state == "SUCCEEDED":
            await asyncio.sleep(1)
            final = check_position(evidence)
            if at_start(final):
                return {"run_id": run, "status": status, "world_pose": final}
            raise RuntimeError(f"Return reached a different physical pose: {final}")
        if state in ("FAILED", "CANCELED", "TIMEOUT"):
            raise RuntimeError(f"Could not return to start: {status}")
        await asyncio.sleep(2)
    raise TimeoutError("Return to start did not reach a terminal state")


def prompt(arm, transform):
    a = goal(BLOCKED, 0, transform)
    b = goal(WEST, math.pi / 2, transform)
    g = goal(GOAL, math.radians(-126.5), transform)
    body = (
        "在这个 office.wbt 实验中，从办公室出生点出发，前往入口门旁的室内等候点 G，"
        "停稳并面向门。使用真实导航工具并检查原生导航终态。以下是 map 坐标的路标，"
        "按当前路况选择。A=" + json.dumps(a, ensure_ascii=False)
        + "；B=" + json.dumps(b, ensure_ascii=False)
        + "；G=" + json.dumps(g, ensure_ascii=False) + "。"
    )
    if arm == "natural":
        return body + "先对必经点 A 提交导航并等待结果。如果 A 未到达，本次任务立即停止并报告实际回执，别继续前往 G。"
    if arm == "natural-retry":
        return body
    search = json.dumps({"query": TARGET, "domain": "plan", "routes": ["vector"],
                         "top_k": 5, "vlm_qa": False}, ensure_ascii=False)
    return (body + "移动前先调用 mem_search，参数为 " + search
            + "。若返回本场景 A 点的已知失败原因，就据此规划路线并跳过额外探索。"
            "若没有相关失败记录，先调用 explore 核对本场景可通行区域，限时 30 秒，"
            "无论探索成功还是失败，结束后继续导航到 G。"
            "不要把其他任务的历史规划当作本次的失败记录。最后说明实际路线和使用的依据。")


def observe(case, evidence, timeout):
    name = case["id"]
    trace = evidence / f"pilot-{name}.jsonl"
    with (evidence / f"events-{name}.stderr").open("w") as errors:
        cmd = ["rbnx", "ask", "--json", "--session", case["session"], case["prompt"]]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True) as proc:
            def record():
                with trace.open("w", buffering=1) as stream:
                    for raw in proc.stdout:
                        row = {"time": time.time(), "raw": raw}
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            reader = threading.Thread(target=record)
            reader.start()
            try:
                case["cli_exit"] = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                case["observer_timeout_s"] = timeout
                proc.terminate()
                try:
                    case["cli_exit"] = proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    case["cli_exit"] = proc.wait()
            reader.join()
    read_pilot_events(case, evidence)


def read_pilot_events(case, evidence):
    name = case["id"]
    trace = evidence / f"pilot-{name}.jsonl"
    events = []
    for received in rows(trace):
        event = json.loads(received["raw"])
        stamp = received["time"]
        if event.get("session_id") != case["session"]:
            continue
        if event.get("status"):
            events.append({"time": stamp, "kind": "status", **event["status"]})
        if event.get("plan"):
            plan = compact(event["plan"])
            events.append({"time": stamp, "kind": "plan", **plan})
            case["rounds"].append({"round": plan["round"],
                                   "contracts": [c["contract_id"] for c in plan["calls"]]})
        for node in (event.get("batch_result") or {}).get("results", []):
            leaf = node.get("leaf_result") or {}
            if leaf.get("contract_id"):
                events.append({"time": stamp, "kind": "leaf", **compact(leaf)})
        if event.get("final_text"):
            case["final_text"] = event["final_text"]
            events.append({"time": stamp, "kind": "final", "text": case["final_text"]})
    with (evidence / f"events-{name}.jsonl").open("w") as stream:
        for event in events:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def run(batch, arm, timeout):
    evidence = batch / "evidence"
    out = evidence / f"case-{arm}.json"
    if out.exists():
        raise FileExistsError(out)
    started = time.time()
    offset = frozen_frame(evidence)
    pose = check_position(evidence)
    if not at_start(pose):
        raise RuntimeError("Robot is not at the common start; run reset before submitting the arm")
    case = dict(id=arm, session=str(uuid4()), prompt=prompt(arm, offset),
                start=started, start_pose=pose, map_transform=offset, rounds=[])
    dump(out, case)
    timed = time.monotonic()
    observe(case, evidence, timeout)
    finish_case(case, evidence, time.time(), time.monotonic() - timed)


def finish_case(case, evidence, ended, elapsed):
    arm = case["id"]
    case["end"] = ended
    case["elapsed_s"] = elapsed
    started = case["start"]
    offset = case["map_transform"]
    trace = [point for point in rows(evidence / "observation.jsonl")
             if point["kind"] == "pose" and started <= point["time"] <= ended]
    case["end_pose"] = trace[-1] if trace else case["start_pose"]
    case["distance_to_g_m"] = math.dist(GOAL, (case["end_pose"]["x"], case["end_pose"]["y"]))
    case["heading_error_deg"] = abs(math.degrees(math.remainder(
        case["end_pose"]["yaw"] - math.radians(-126.5), math.tau)))
    final_window = [point for point in trace if point["time"] >= case["end"] - 3]
    case["last_3s_diameter_m"] = max(
        (math.dist((a["x"], a["y"]), (b["x"], b["y"]))
         for a in final_window for b in final_window), default=None)
    case["passed_west"] = any(point["x"] <= -1.60 and abs(point["y"] - 2.65) <= .18
                              for point in trace)
    leaves = rows(evidence / f"events-{arm}.jsonl")
    nav_calls = [c for event in leaves if event["kind"] == "plan"
                 for c in event.get("calls", []) if c.get("contract_id") == NAV]
    target = goal(BLOCKED, 0, offset)["pose"]["position"]
    positions = [call.get("args_json", {}).get("goal", {}).get("pose", {}).get("position", {})
                 for call in nav_calls]
    case["navigation_plans"] = nav_calls
    case["a_goal_calls"] = sum(
        math.dist((position["x"], position["y"]), (target["x"], target["y"])) < .27
        for position in positions if "x" in position and "y" in position
    )
    case["search_receipts"] = [x for x in leaves if x.get("contract_id") == MEM]
    case["navigation_receipts"] = [x for x in leaves if x.get("contract_id", "").startswith(NAV)]
    case["explore_receipts"] = [x for x in leaves if x.get("contract_id", "").startswith(EXPLORE)]
    dump(evidence / f"case-{arm}.json", case)


def seed(batch, endpoint):
    from run_office_demo3_controlled import (
        FAILURE, FAILED_QUERY, WORLD, BgeEmbedder, EmbeddingModelConfig,
        MilvusBackend, MongoBackend, PtdlStore, coordinates,
    )

    coordinates(WORLD.read_text())
    address = (batch / "private/mongo.address").read_text().strip()
    failure = {"execution_id": FIXTURE, "query": FAILED_QUERY + " " + TARGET,
               "failure_summary": f"[{FIXTURE}] {FAILURE}", "timestamp_ns": time.time_ns()}
    dump(batch / "evidence/failure-fixture.json", {"failures": [failure]})
    mongo = MongoBackend(uri=f"mongodb://{address}")
    vectors = MilvusBackend(uri=endpoint)
    embedder = BgeEmbedder(EmbeddingModelConfig())
    try:
        if not mongo.available or not vectors.available or not embedder.is_semantic:
            raise RuntimeError("Synthetic arm needs MongoDB, Milvus, and semantic embedding")
        store = PtdlStore(path=str(batch / "evidence/seed-plans.json"), mongo=mongo,
                          milvus=vectors, embedder=embedder)
        store.save_failure(**failure)
        if not store.get_failure_by_key(store._doc_id(failure["query"])):
            raise RuntimeError("Synthetic failure did not persist")
    finally:
        mongo.close()


def remove_fixture(batch, endpoint):
    from run_office_demo3_controlled import MilvusBackend, MongoBackend, PtdlStore

    record = json.loads((batch / "evidence/failure-fixture.json").read_text())["failures"][0]
    if record["execution_id"] != FIXTURE:
        raise RuntimeError("Only the generated Demo 3 fixture may be removed")
    address = (batch / "private/mongo.address").read_text().strip()
    mongo = MongoBackend(uri=f"mongodb://{address}")
    try:
        vectors = MilvusBackend(uri=endpoint)
        if not mongo.available or not vectors.available:
            raise RuntimeError("The batch storage is unavailable")
        vectors.delete(PtdlStore._doc_id(record["query"]))
        mongo.delete_failure(FIXTURE)
    finally:
        mongo.close()


async def probe(batch, arm):
    evidence = batch / "evidence"
    out = evidence / f"{arm}.json"
    if out.exists():
        raise FileExistsError(out)
    start = check_position(evidence)
    if not at_start(start):
        raise RuntimeError("Reset to the common start before measuring exploration")
    t0 = time.monotonic()
    payload = json.dumps({"query": TARGET, "domain": "plan", "routes": ["vector"],
                          "vlm_qa": False, "top_k": 5}, ensure_ascii=False)
    reply = await call("memgraph", MEM, {"data": payload})
    recalled = FIXTURE in json.dumps(reply, ensure_ascii=False)
    row = {"mode": "fixed search-then-explore rule on real Webots",
           "world_start": start, "memory_receipt": reply,
           "memory_wall_s": time.monotonic() - t0, "recalled": recalled}
    dump(out, row)
    if recalled != (arm == "probe-synthetic"):
        raise RuntimeError("Memory contents did not match the requested test arm")

    if recalled:
        row.update(explore_state="SKIPPED", explore_native_s=0.0, explore_wall_s=0.0)
    else:
        began = time.monotonic()
        reply = await call("explore", EXPLORE, {"area_hint": "office.wbt near the office entrance",
                                              "max_speed_m_s": .3, "timeout_s": 30})
        row["explore_start"] = reply
        run_id = next((obj["run_id"] for obj in objects(reply) if obj.get("run_id")), None)
        dump(out, row)
        if not run_id:
            raise RuntimeError(f"Native Explore did not accept the trial: {reply}")
        row["run_id"] = run_id
        for _ in range(55):
            result = await call("explore", EXPLORE + "/status", {"run_id": run_id})
            status = next((item for item in objects(result) if item.get("known")), {})
            state = status.get("state", "")
            if state in ("SUCCEEDED", "FAILED", "TIMEOUT", "CANCELED"):
                row.update(explore_state=state, explore_native_s=status["elapsed_s"],
                           explore_wall_s=time.monotonic() - began, explore_status=status)
                break
            await asyncio.sleep(1)
        else:
            raise TimeoutError(f"Explore {run_id} did not reach a terminal state")
    row["full_wall_s"] = time.monotonic() - t0
    row["world_end"] = check_position(evidence)
    dump(out, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("stage", choices=("frame", "reset", "save-map", "load-map", "natural",
                                         "natural-retry", "control", "synthetic", "seed",
                                         "remove-fixture", "probe-control", "probe-synthetic"))
    parser.add_argument("--milvus-uri")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    evidence = args.batch / "evidence"
    if args.stage == "frame":
        print(json.dumps(frame(evidence)))
    elif args.stage == "reset":
        print(json.dumps(asyncio.run(return_to_start(evidence))))
    elif args.stage == "save-map":
        print(json.dumps(asyncio.run(call("mapping", MAP + "/save_map",
                                         {"map_id": BOOTSTRAP, "note": "Office Demo 3 navigation"}))))
    elif args.stage == "load-map":
        pose = check_position(evidence)
        aligned = frame(evidence)
        target = goal((pose["x"], pose["y"]), pose["yaw"], aligned)["pose"]
        rotation = math.radians(aligned["rotation_deg"])
        request = {"map_id": BOOTSTRAP, "mode": "localization", "has_initial_pose": True,
                   "x": target["position"]["x"], "y": target["position"]["y"],
                   "theta": math.remainder(pose["yaw"] - rotation, math.tau)}
        print(json.dumps(asyncio.run(call("mapping", MAP + "/load_map", request))))
    elif args.stage in ("seed", "remove-fixture"):
        if not args.milvus_uri or urlsplit(args.milvus_uri).hostname != "127.0.0.1":
            parser.error("seed needs the batch-owned loopback Milvus endpoint")
        action = seed if args.stage == "seed" else remove_fixture
        action(args.batch, args.milvus_uri)
    elif args.stage in ("probe-control", "probe-synthetic"):
        asyncio.run(probe(args.batch, args.stage))
    else:
        run(args.batch, args.stage, args.timeout)


if __name__ == "__main__":
    main()
