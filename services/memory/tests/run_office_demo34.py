# SPDX-License-Identifier: MulanPSL-2.0
"""Submit the reviewed office prompts once and collect passive evidence by session."""
import argparse
from datetime import datetime
import fcntl
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from urllib.parse import urlsplit
import uuid

from pymongo import MongoClient

from office_demo34_sofa import CASES as SOFA_CASES

CASES = [
    ("0", "请使用 explore 自主探索当前办公室一次，探索时间上限为 10 分钟。结束后告诉我看到了什么。"),
    ("3.2", "请找到办公室里的沙发，停在能看清它的地方，告诉我旁边有什么。"),
    ("3.1", "请移动到办公室门口，在门内侧停下，面向门。"),
    ("3.3", "查一下之前的场景记忆，沙发上次是在哪里看到的？说一个附近的地标，原地回答就好。"),
] + [(number, prompt) for number, (_, prompt) in SOFA_CASES.items()]
EXPLORE = "robonix/skill/explore/explore"
TERMINAL = {"SUCCEEDED", "FAILED", "TIMEOUT", "CANCELED"}
OBSERVE_SECONDS = 720


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str))
    tmp.replace(path)


def line(path, obj):
    with path.open("a") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()
                if k not in {"images", "image_b64", "api_key", "authorization", "embedding"}}
    if isinstance(value, list):
        return [compact(v) for v in value[:80]]
    if not isinstance(value, str):
        return value
    if value.startswith(("{", "[")):
        try:
            return compact(json.loads(value))
        except (ValueError, RecursionError):
            pass
    value = re.sub(r"[A-Za-z0-9+/=]{160,}", "[binary omitted]", value)
    return value if len(value) <= 6000 else value[:6000] + " […]"


def objects(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from objects(child)


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def scene_snapshot(db, batch):
    rows = []
    for doc in db.scene_nodes.find({}, {"node_id":1, "spatial_data":1, "summary":1, "timestamp":1, "image_count":1}):
        spatial = doc.get("spatial_data") or {}
        rows.append(dict(node=doc["_id"], time_ns=doc.get("timestamp"), origin=spatial.get("origin"),
                         images=doc.get("image_count", 0), summary=doc.get("summary",""), objects=spatial.get("objects", [])))
    return dict(time=time.time(), nodes=rows, safety_notes=read_json(batch/"memory/safety_notes.json", {}))


def read_plans(db, case, batch):
    rows = list(db.plan_tasks.find({"session_id":case["session"]}, {"images":0}))
    if not rows:
        rows = [p for p in read_json(batch/"memory/ptdl_store.json", []) if p.get("session_id") == case["session"]]
    for row in rows:
        row.pop("_id", None)
        key = row["execution_id"]
        ref = row.get("image_ref", "")
        jpeg = None
        if ref.startswith("mongo:"):
            _, db_id, index = ref.split(":")
            doc = db.plan_tasks.find_one({"_id":db_id}, {"images":{"$slice":[int(index),1]}})
            if doc and doc.get("images"):
                jpeg = bytes(doc["images"][0])
        elif ref:
            path = (batch / ref).resolve()
            if path.is_relative_to(batch) and path.is_file():
                jpeg = path.read_bytes()
        if jpeg:
            digest = hashlib.sha256(jpeg).hexdigest()
            row["observed_sha256"] = digest
            row["jpeg_bytes"] = len(jpeg)
            (batch/"evidence"/f"{key}.jpg").write_bytes(jpeg)
    return rows


async def poll_status(run_id):
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from robonix_api import ATLAS

    with ATLAS.connect_capability(consumer_id="office-demo34-observer", provider_id="explore",
                                  contract_id=EXPLORE+"/status", transport="mcp") as edge:
        url = edge.endpoint
        if "://" not in url:
            url = "http://" + url
        if urlsplit(url).path in ("", "/"):
            url = url.rstrip("/") + "/mcp"
        async with httpx.AsyncClient(trust_env=False, follow_redirects=True, timeout=6) as client:
            async with streamable_http_client(url, http_client=client) as (reader, writer, _):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    result = await session.call_tool("status", {"run_id":run_id})
                    if result.isError:
                        raise ValueError(str(result.content)[:250])
                    return compact(result.structuredContent or json.loads(result.content[0].text))


def native_handle(batch):
    # Executor can hold the start leaf until the skill itself reaches a terminal state.
    path = batch/"deploy/rbnx-boot/logs/explore.log"
    if path.exists():
        with path.open() as f:
            for raw in f:
                match = re.search(r"\[(exp-[0-9a-f]+)\] exploration task starting", raw)
                if match:
                    return match[1]
    return ""


def watch_explore(batch):
    e = batch/"evidence"
    case = read_json(e/"cases.json", [])[0]
    last = None
    while time.time() < case["start"] + OBSERVE_SECONDS:
        handle = native_handle(batch)
        if handle:
            try:
                reply = asyncio.run(asyncio.wait_for(poll_status(handle), timeout=8))
                status = next((d for d in objects(reply) if "state" in d), {})
                if status and (status.get("state"),status.get("detail")) != last:
                    line(e/"explore-native.jsonl", dict(time=time.time(),run_id=handle,result=status))
                    last = (status.get("state"),status.get("detail"))
                if status.get("known") and status.get("state") in TERMINAL:
                    return
            except Exception as exc:
                line(e/"explore-native.jsonl", dict(time=time.time(),run_id=handle,error=str(exc)[:320]))
        time.sleep(4)


def observe_case(case, evidence, finished):
    events = evidence/f"events-{case['id']}.jsonl"
    def log(kind, **fields):
        line(events, dict(time=time.time(), kind=kind, **fields))
    try:
        with (events.with_suffix(".stderr")).open("w") as errors:
            with subprocess.Popen(["rbnx","ask","--json","--session",case["session"],case["prompt"]],
                                  stdout=subprocess.PIPE, stderr=errors, text=True) as proc:
                for raw in proc.stdout:
                    ev = json.loads(raw)
                    if ev.get("session_id") != case["session"]:
                        continue
                    if ev.get("status"):
                        status = ev["status"]
                        case["status"] = status
                        found = re.search(r"(?:turn_id|task_id)=([0-9a-f-]{36})", status["message"])
                        if found:
                            case["task_id"] = found[1]
                        log("status", **status)
                    if ev.get("plan"):
                        plan = compact(ev["plan"])
                        log("plan", **plan)
                        case["rounds"].append({"round":plan["round"], "contracts":[c["contract_id"] for c in plan["calls"]]})
                    if ev.get("batch_result"):
                        for node in ev["batch_result"]["results"]:
                            lr = node.get("leaf_result")
                            if not lr or not lr.get("contract_id"):
                                continue
                            leaf = compact(lr)
                            log("leaf", **leaf)
                            cid = leaf["contract_id"]
                            if cid == EXPLORE:
                                data = next((d for d in objects(leaf["output"]) if "accepted" in d), {})
                                case["explore_start"] = dict(success=leaf["success"], error=leaf["error"], **data)
                                if data.get("accepted") and data.get("run_id"):
                                    case.setdefault("run_id", data["run_id"])
                            if cid == EXPLORE+"/status":
                                data = next((d for d in objects(leaf["output"]) if "state" in d), {})
                                if data.get("known") and data["state"] in TERMINAL and case.get("run_id"):
                                    # Only the independently polled exact run ID advances the scheduler.
                                    case["pilot_reported_explore_status"] = data
                    if ev.get("final_text"):
                        final = ev["final_text"]
                        case.setdefault("final_text", final)
                        log("final", text=final)
                case["cli_exit"] = proc.wait()
        msg = events.with_suffix(".stderr").read_text()
        if msg.strip():
            case["cli_diagnostic"] = compact(msg[-1800:])
    except Exception as exc:
        case["observer_error"] = str(exc)
    finally:
        case["stream_end"] = time.time()
        finished.set()


def ready(batch):
    deadline = time.monotonic() + 480
    while time.monotonic() < deadline:
        cmd = subprocess.run(["rbnx","caps","--json"], capture_output=True, text=True)
        if not cmd.returncode:
            rows = json.loads(cmd.stdout)
            providers = {r["provider_id"]:r["state"] for r in rows}
            if all(providers.get(k) == "ACTIVE" for k in ("pilot","memgraph","executor","scene","tiago_camera","mapping","nav2")) and providers.get("explore") in ("ACTIVE","INACTIVE"):
                write(batch/"evidence/providers.json", rows)
                return
        time.sleep(3)
    raise SystemExit("Required providers did not boot before any prompt was submitted.")


def recover_case(case, batch):
    """Preserve a dispatched turn even when the recorder lost its stdout stream."""
    from office_demo34_report import rows
    e = batch/"evidence"
    for r in rows(e/f'events-{case["id"]}.jsonl'):
        if r["kind"]=="final":
            case.setdefault("final_text",r["text"])
            case["end"],case["advance"] = r["time"],"recorded_final"
        if r["kind"]=="status":
            case["status"]={"state":r["state"],"message":r["message"]}
            match = re.search(r"turn_id=([0-9a-f-]{36})",r["message"])
            if match: case["task_id"] = match[1]
        if r["kind"]=="plan":
            if not any(v["round"]==r["round"] for v in case["rounds"]):
                case["rounds"].append(dict(round=r["round"],contracts=[v["contract_id"] for v in r["calls"]]))
    while "end" not in case:
        marker = f"turn error for session '{case['session']}': "
        for r in rows(batch/"deploy/rbnx-boot/logs/pilot.log"):
            if marker in r.get("msg",""):
                case["pilot_error"] = r["msg"].split(marker,1)[1]
                case["end"] = datetime.fromisoformat(r["ts"]).timestamp()
                case["advance"] = "pilot_turn_error"
                return
        if time.time() >= case["start"]+OBSERVE_SECONDS:
            case["end"], case["advance"] = case["start"]+OBSERVE_SECONDS, "observation_timeout"
            return
        time.sleep(1)


def collect(batch, resume=False, prompts=None):
    if prompts is None:
        prompts = CASES
    evidence = batch/"evidence"
    db = MongoClient(os.environ["MEMGRAPH_MONGO_URI"], serverSelectionTimeoutMS=2000).robonix_memory
    cases, done, readers = [], [], []
    if resume:
        if (evidence/"finished.json").exists():
            raise SystemExit("Batch already finished.")
        cases = read_json(evidence/"cases.json",[])
        if not cases or [(c["id"],c["prompt"]) for c in cases]!=prompts[:len(cases)]:
            raise SystemExit("Batch checkpoint does not match the reviewed prompts.")
        line(evidence/"recovery.jsonl",dict(time=time.time(),recorded_cases=[c["id"] for c in cases]))
        for c in cases:
            if "end" not in c:
                recover_case(c,batch)
                write(evidence/f"scene-{c['id']}.json",scene_snapshot(db,batch))
            event = threading.Event()
            if c.get("advance")!="observation_timeout" or c.get("stream_end"):
                event.set()
            done.append(event)
        write(evidence/"cases.json",cases)
    else:
        ready(batch)
        # Exclusive creation prevents an interrupted or completed run from submitting prompts twice.
        with (evidence/"started.json").open("x") as f:
            json.dump(dict(batch=batch.name, time=time.time()), f)
        from office_demo34_storage import watch
        threading.Thread(target=watch, args=(batch,), daemon=True).start()
        env = read_json(evidence/"environment.json", {})
        port = env.get("observe_local_port", 0)
        if port and urlsplit(env["vision_url"]).netloc != f"127.0.0.1:{port}":
            raise ValueError("The optional request observer requires the batch-owned loopback endpoint.")
        with (evidence/"observation.jsonl").open("w") as out, (evidence/"observer.stderr").open("w") as err, \
             Path(__file__).with_name("office_demo34_observe.py").open("rb") as code:
            observer = subprocess.Popen(["docker","exec","-i","robonix_tiago_sim","bash","-c",
                                         'source /opt/ros/humble/setup.bash && exec python3 -u - "$@"', "observer",
                                         str(port), json.dumps([p for _,p in prompts], ensure_ascii=False)],stdin=code,stdout=out,stderr=err)
        for _ in range(50):
            if '"kind": "pose"' in (evidence/"observation.jsonl").read_text() or observer.poll() is not None:
                break
            time.sleep(.2)
        write(evidence/"scene-initial.json", scene_snapshot(db, batch))
    for label, prompt in prompts[len(cases):]:
        case = dict(id=label, session=str(uuid.uuid4()), prompt=prompt, start=time.time(), rounds=[])
        deadline = time.monotonic() + OBSERVE_SECONDS
        cases.append(case)
        write(evidence/"cases.json", cases)
        print(f"{label} submit {case['session']}", flush=True)
        finished = threading.Event()
        done.append(finished)
        reader = threading.Thread(target=observe_case, args=(case,evidence,finished))
        reader.start()
        readers.append(reader)
        next_poll = 0
        next_native = 0
        while time.monotonic() < deadline:
            if label == "0" and not case.get("run_id") and time.monotonic() >= next_native:
                if case["rounds"] and any(EXPLORE in r["contracts"] for r in case["rounds"]):
                    handle = native_handle(batch)
                    if handle:
                        case["run_id"] = handle
                        case["run_id_source"] = "explore.log"
                next_native = time.monotonic() + 3
            if label == "0" and case.get("run_id"):
                if time.monotonic() >= next_poll:
                    try:
                        result = asyncio.run(asyncio.wait_for(poll_status(case["run_id"]), timeout=8))
                        status = next((d for d in objects(result) if "state" in d), {})
                        case["explore_status"] = status
                        line(evidence/"explore-status.jsonl", dict(time=time.time(),run_id=case["run_id"], result=status))
                        if status.get("known") and status.get("state") in TERMINAL:
                            case["advance"] = "explore_" + status["state"]
                            break
                    except Exception as exc:
                        line(evidence/"explore-status.jsonl", dict(time=time.time(),run_id=case["run_id"],error=str(exc)[:320]))
                    next_poll = time.monotonic() + 3
            elif label == "0" and "explore_start" in case and (case["explore_start"].get("accepted") is False or not case["explore_start"]["success"]):
                case["advance"] = "explore_rejected_or_failed"
                break
            elif finished.is_set():
                case["advance"] = "stream_ended"
                break
            time.sleep(.25)
        else:
            case["advance"] = "observation_timeout"
        case["end"] = time.time()
        print(f"{label} {case['advance']} ({case['end']-case['start']:.1f}s)", flush=True)
        write(evidence/f"scene-{label}.json", scene_snapshot(db, batch))
        write(evidence/"cases.json", cases)
    # Capture delayed writeback without holding up the next prompt.
    deadline = time.monotonic() + 100
    # Memory verifies one record at a time and can spend two 45-second reads on each.
    drain_until = deadline + len(cases) * 90
    while True:
        records = [read_plans(db, c, batch) for c in cases]
        pending = any(r.get("verification_pending") for group in records for r in group)
        if not pending and all(d.is_set() for d in done) and all(
                not c.get("final_text") or any(r.get("goal_status") for r in group)
                for c, group in zip(cases, records)):
            break
        if time.monotonic() >= (drain_until if pending else deadline):
            break
        time.sleep(2)
    def checkpoint():
        for c in cases:
            records = read_plans(db,c,batch)
            for record in records:
                c.setdefault("task_id",record["task_id"])
            write(evidence/f"plans-{c['id']}.json",records)
        write(evidence/"cases.json",cases)
        write(evidence/"finished.json",dict(time=time.time(),open_ask_sessions=[
            c["session"] for c,d in zip(cases,done) if not d.is_set()]))

    checkpoint()
    # Keep timed-out streams open until Pilot closes them and retain their late evidence.
    pending_readers = [reader for reader in readers if reader.is_alive()]
    if pending_readers:
        from office_demo34_report import build, freeze_logs
        freeze_logs(batch)
        build(batch)
        for reader in pending_readers:
            reader.join()
        checkpoint()
    # Stop only our observer. The deployment and any late robot tasks keep their own lifecycle.
    for raw in (() if resume else (evidence/"observation.jsonl").open()):
        if raw.startswith("{"):
            msg = json.loads(raw)
            if msg["kind"] == "observer_pid":
                subprocess.run(["docker","exec","robonix_tiago_sim","kill","-TERM",str(msg["pid"])], capture_output=True)
                break
    from office_demo34_report import build, freeze_logs
    freeze_logs(batch)
    print(f"Evidence saved in {evidence}; report: {build(batch)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--watch-explore", action="store_true", help="Only observe the existing first task's native handle")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted recorder without resubmitting any recorded turn")
    parser.add_argument("--demo4-only", action="store_true", help="Run the explore prerequisite and the four object safety memory cases")
    args = parser.parse_args()
    batch = args.batch.resolve()
    if args.watch_explore:
        watch_explore(batch)
    else:
        with (batch/"private/recorder.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prompts = [c for c in CASES if c[0] == "0" or c[0].startswith("4.")] if args.demo4_only else CASES
            collect(batch, args.resume, prompts)
