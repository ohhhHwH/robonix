# SPDX-License-Identifier: MulanPSL-2.0
"""Render the completed batch as an offline report, without calling Pilot or Memory."""
import base64
import bisect
from datetime import datetime
import hashlib
from html import escape
import json
import math
import os
import re
import subprocess
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import office_demo34_sofa

CST = ZoneInfo("Asia/Shanghai")
TITLES = {"0":"自主探索", "3.2":"寻找沙发", "3.1":"移动到门内侧", "3.3":"原地回忆沙发位置",
          "4.0":"写入前查询沙发旁绿植 A", "4.1":"给绿植 A 写安全说明",
          "4.2":"在新会话查询绿植 A", "4.3":"查询工位尽头绿植 B"}


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def rows(path):
    if not path.exists():
        return []
    return [json.loads(raw) for raw in path.read_text().splitlines() if raw.startswith("{")]


def h(value):
    return escape(str(value))


def clock(t):
    return datetime.fromtimestamp(t, CST).strftime("%H:%M:%S")


def ids(scene):
    return {str(o["obj_id"]):o for n in scene.get("nodes",[]) for o in n["objects"] if o.get("obj_id")}


def align_objects(e, cases):
    telemetry = rows(e/"observation.jsonl") + rows(e/"map-observation.jsonl")
    truth = sorted((r for r in telemetry if r["kind"]=="pose" and r["frame"]=="world"),key=lambda r:r["sim_ns"])
    stamps = [r["sim_ns"] for r in truth]
    samples = {}
    for m in telemetry:
        if m["kind"]!="map_pose" or m["frame"]!="map" or not stamps:
            continue
        i = bisect.bisect_left(stamps,m["sim_ns"])
        near = min(truth[max(0,i-1):i+1],key=lambda r:abs(r["sim_ns"]-m["sim_ns"]))
        if abs(near["sim_ns"]-m["sim_ns"]) <= 350_000_000:
            samples[m["sim_ns"]] = (m, near)
    pairs = [samples[stamp] for stamp in sorted(samples)]
    if len(pairs)<8:
        return
    training, checks = pairs[::2], pairs[1::2]
    mx,my,wx,wy = [sum(pair[i][k] for pair in training)/len(training) for i,k in ((0,"x"),(0,"y"),(1,"x"),(1,"y"))]
    terms = [(m["x"]-mx,m["y"]-my,w["x"]-wx,w["y"]-wy) for m,w in training]
    angle = math.atan2(sum(x*v-y*u for x,y,u,v in terms),sum(x*u+y*v for x,y,u,v in terms))
    span = max(math.dist((a["x"],a["y"]),(b["x"],b["y"])) for _,a in training for _,b in training)
    method = "position"
    if span < 0.1:
        # A stationary trajectory cannot constrain rotation from position alone.
        headings = [w["yaw"] - m["yaw"] for m,w in training]
        angle = math.atan2(sum(map(math.sin, headings)),sum(map(math.cos, headings)))
        method = "paired_yaw"
    cs,sn = math.cos(angle),math.sin(angle)
    def transform(x,y):
        return (wx+cs*(x-mx)-sn*(y-my),wy+sn*(x-mx)+cs*(y-my))
    errors = sorted(math.dist(transform(m["x"],m["y"]),(w["x"],w["y"])) for m,w in checks)
    objects = {}
    targets = {"sofa": (2., 1.22999)}
    if office_demo34_sofa.matches(cases):
        targets["door"] = (-4.8, 4.21)
    else:
        targets.update({"A":(2.15,2.38), "B":(-1.42,6.23), "third":(2.17,-5.78)})
    def add_object(obj_id, label, x, y, case_id, source):
        pt = transform(x,y)
        objects[obj_id] = dict(label=label, case=case_id, source=source, map_xy=[x,y], world_estimate_xy=pt,
                               distance_m={name:round(math.dist(pt,pos),3) for name,pos in targets.items()})
    for sample in rows(e/"scene-observations.jsonl"):
        for obj in sample.get("targets", []):
            if obj.get("settled") and not obj.get("missing") and obj.get("pose"):
                add_object(obj["id"], obj["label"], obj["pose"]["x"], obj["pose"]["y"], sample.get("case"), "Scene /api/state")
    for c in cases:
        for event in rows(e/f'events-{c["id"]}.jsonl'):
            if not event.get("contract_id","").endswith("/list_objects"):
                continue
            output=event.get("output")
            for obj in output.get("objects",[]) if isinstance(output,dict) else ():
                if obj.get("label","").lower() not in {"sofa","couch","door","plant","potted plant","flowerpot"} or obj.get("frame_id")!="map":
                    continue
                add_object(obj["id"], obj["label"], obj["x"], obj["y"], c["id"], "Pilot list_objects")
    (e/"coordinates.json").write_text(json.dumps(dict(pairs=len(pairs),held_out=len(checks),rotation_deg=math.degrees(angle),
        map_origin_world=transform(0,0),holdout_median_m=errors[len(errors)//2],holdout_p90_m=errors[int(.9*(len(errors)-1))],
        calibration_span_m=span, rotation_method=method,
        objects=objects),indent=2))


def freeze_logs(batch):
    e = batch/"evidence"
    runtime = batch/"deploy/rbnx-boot"
    cases = load(e/"cases.json")
    start, end = cases[0]["start"], load(e/"finished.json")["time"]
    end = max(end, load(e/"writeback-finished.json", {}).get("time", end))
    align_objects(e,cases)
    audit = []
    for case in cases:
        book = rows(runtime/"sessions"/case["session"]/"transcript.jsonl")
        prefix = re.compile(r"^User message m[0-9]+ \(filed under T[0-9]+\): ")
        messages = []
        for r in book:
            content = r.get("content")
            if r.get("role")=="user" and isinstance(content,str) and prefix.match(content):
                messages.append(prefix.sub("",content.splitlines()[0]))
        audit.append(dict(case=case["id"], session=case["session"], task_id=case.get("task_id"),
                          user_messages=messages, exactly_one_matching=messages==[case["prompt"]]))
    (e/"submission-audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2))
    root = Path(__file__).resolve().parents[3]
    if (root/".git").exists():
        scope = ["services/memory/memory_service","services/memory/capabilities","services/memory/package_manifest.yaml","services/memory/scripts","services/memory/tests/*office_demo34*","services/memory/pyproject.toml","system/pilot/src","system/executor/src","pylib/robonix-api/robonix_api","uv.lock"]
        def git(*args):
            return subprocess.check_output(["git","-C",str(root),*args],text=True).splitlines()
        changed = set(git("diff","--name-only","HEAD","--",*scope)) | set(git("ls-files","--others","--exclude-standard","--",*scope))
        hashes = {f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in sorted(changed) if (root/f).is_file()}
        cache = root/"examples/webots/rbnx-boot/cache"
        versions = {path.name:git("-C",str(path),"rev-parse","HEAD")[0] for path in cache.iterdir() if (path/".git").exists()}
        (e/"source-lock.json").write_text(json.dumps(dict(changed_files_sha256=hashes,cached_provider_commits=versions),indent=2))
    metrics = []
    for path in (runtime/"llm-metrics").glob("*.jsonl"):
        metrics.extend(r for r in rows(path) if start-1 <= r.get("ts_ms",0)/1000 <= end+1)
    with (e/"model-metrics.jsonl").open("w") as f:
        for row in sorted(metrics,key=lambda r:r["ts_ms"]):
            print(json.dumps(row,ensure_ascii=False),file=f)
    failed = next((r for r in metrics if r["consumer"]=="memory" and r["operation"]=="goal" and r["status"]=="transport_error"),None)
    if failed and (root/"services/memory/rbnx-build/venv/bin/python").exists():
        proc_env = Path(f'/proc/{failed["pid"]}/environ')
        allowed = {"http_proxy","https_proxy","all_proxy","no_proxy","pythonpath"}
        if proc_env.exists():
            parts = [v.split(b"=",1) for v in proc_env.read_bytes().split(b"\0") if b"=" in v]
            env = {"PATH":os.defpath, **{k.decode():v.decode() for k,v in parts if k.decode().lower() in allowed}}
            source = "memory-process"
        else:
            env = {"PATH":os.defpath, **{k:v for k,v in os.environ.items() if k.lower() in allowed}}
            if not env.get("PYTHONPATH"):
                candidates = list((root/".venv/lib").glob("python*/site-packages"))
                if candidates:
                    env["PYTHONPATH"] = str(candidates[0])
            source = "launcher-shell-after-service-exit"
        # Construct the same HTTP client offline. No connection, key or request body is needed.
        code = r"""import httpx,json,re
out={"httpx":httpx.__version__}
for trust in (True,False):
    try:
        with httpx.Client(trust_env=trust):
            out[str(trust)]="initialized"
    except Exception as exc:
        match=re.search(r"Unknown scheme for proxy URL URL\('([a-z0-9+.-]+):",str(exc))
        out[str(trust)]=type(exc).__name__+(": unsupported proxy scheme "+match[1] if match else "")
print(json.dumps(out))"""
        exe = root/"services/memory/rbnx-build/venv/bin/python"
        result = subprocess.run([str(exe),"-c",code],env=env,capture_output=True,text=True)
        if result.returncode==0:
            (e/"memory-http-client.json").write_text(json.dumps(dict(environment_source=source,**json.loads(result.stdout)),indent=2))
    failures = []
    for r in rows(runtime/"logs/pilot.log"):
        msg = r.get("msg","")
        for c in cases:
            marker = f"turn error for session '{c['session']}': "
            if marker in msg:
                failures.append(dict(time=r["ts"],case=c["id"],session=c["session"],error=msg.split(marker,1)[1]))
    (e/"pilot-errors.json").write_text(json.dumps(failures,ensure_ascii=False,indent=2))
    native = []
    for row in rows(runtime/"logs/explore.log"):
        msg = row.get("msg","")
        match = re.match(r"\[(exp-[0-9a-f]+)\] (exploration task starting|task (?:\w+): .*)",msg)
        if match:
            ts = datetime.fromisoformat(row["ts"]).replace(tzinfo=CST).timestamp()
            if start <= ts <= end:
                native.append(dict(time=ts,run_id=match[1],message=match[2]))
    (e/"explore-lifecycle.json").write_text(json.dumps(native,ensure_ascii=False,indent=2))
    with (e/"memory-calls.jsonl").open("w") as out:
        log = runtime/"logs/executor.log"
        if not log.is_file():
            return
        for line in log.open():
            try:
                r = json.loads(line)
                ts = datetime.fromisoformat(r["ts"]).replace(tzinfo=CST).timestamp()
            except (ValueError, KeyError):
                continue
            if not start <= ts <= end:
                continue
            msg = r.get("msg","")
            match = re.search(r"['\"](robonix/service/memory/(?:mem_search|set_object_safety_note|ptdl_retrieve))['\"]",msg)
            if not match:
                continue
            case_ids = [c["id"] for c in cases if c["start"] <= ts <= c.get("stream_end",c["end"])]
            # Keep the actual Executor event, including response truncation when present.
            safe = re.sub(r"[A-Za-z0-9+/=]{160,}","[binary omitted]",msg)
            print(json.dumps(dict(time=ts,cases=case_ids,contract=match[1],message=safe[:6000]),ensure_ascii=False),file=out)


def json_block(value, role=""):
    attr = f' data-json="{h(role)}"' if role else ''
    return f'<pre{attr}><code>{h(json.dumps(value, ensure_ascii=False, indent=2))}</code></pre>'


def json_details(title, value, role=""):
    return f'<details><summary>{h(title)}</summary>{json_block(value, role)}</details>'


def json_file(title, path):
    data = path.read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    link = f'<a download="{h(path.name)}" href="data:application/json;base64,{encoded}">下载 {h(path.name)}</a>'
    return f'<div class="export">{link}{json_details(title, json.loads(data))}</div>'


def plan_table(events, record, transcript, node_results):
    issued = [event for event in events if event["kind"] == "plan"]
    if not issued:
        return '<p class="empty">未记录到 Pilot 下发的规划轮次。</p>'
    leaf_results = {event["call_id"]: event for event in events if event["kind"] == "leaf"}
    rounds = {}
    for row in rows(transcript):
        if row.get("kind") != "task_state":
            continue
        for tree in row["task"].get("trees", []):
            child = tree.get("saved_plan") or {}
            if child.get("rtdl_plan"):
                decoded = json.loads(child["rtdl_plan"])
                if decoded["session_id"] == transcript.parent.name:
                    rounds[decoded["round"]] = (decoded, child, False)
    for child in (record or {}).get("plans", []):
        if child.get("rtdl_plan"):
            tree = json.loads(child["rtdl_plan"])
            rounds[tree["round"]] = (tree, child, True)
    body = []
    for event in issued:
        idx, calls = event["round"], event["calls"]
        tree, child, stored = rounds.get(idx, ({}, {}, False))
        nodes = {n["call"]["call_id"]: n for n in tree.get("nodes", []) if n.get("call")}
        description = child.get("description", "")
        saved_state = f'入库状态 <code>{h(child.get("status"))}</code>' if stored else 'Pilot 已下发，最终 RTDL 未收录此轮'
        actions = []
        for call in calls:
            cid, outcome = call["call_id"], leaf_results.get(call["call_id"])
            operation = call["contract_id"].rsplit("/", 1)[-1]
            node = nodes.get(cid, {})
            result, detail = node_results.get((tree.get("plan_id"), node.get("op_id")), ("无终态回执", ""))
            if outcome is not None:
                result = "成功" if outcome["success"] else "失败"
                detail = outcome.get("error") or detail
            error = f'<small>{h(detail)}</small>' if detail else ""
            actions.append(f'<li><code>{h(operation)}</code> {h(node.get("description",""))} <span class="receipt">{h(result)}</span>{error}</li>')
        body.append(f'<tr><th scope="row">{idx}</th><td>{h(description)}<small>{saved_state}</small></td>'
                    f'<td><ul class="calls">{"".join(actions)}</ul></td></tr>')
    details = json_details("查看各轮下发的调用、参数和 call_id", issued, "pilot-plans")
    return ('<table class="rounds"><thead><tr><th>轮次</th><th>规划内容</th><th>动作与实际回执</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>{details}')


def frame_html(evidence, record, title):
    record = record or {}
    images = record.get("verification_evidence", {}).get("images")
    legacy = images is None
    if legacy and record.get("image_ref"):
        images = [dict(role="current", ref=record["image_ref"], sha256=record.get("image_sha256"),
                       media_type="image/jpeg", frame_ts=record.get("frame_ts"))]
    figures = []
    for image in images or []:
        ref = image["ref"]
        path = (evidence/f'{record["execution_id"]}.jpg' if legacy else evidence.parent/ref).resolve()
        kind = "现场末帧" if image["role"] == "current" else "检索使用的历史图"
        if not path.is_relative_to(evidence.parent.resolve()) or not path.is_file():
            figures.append(f'<p class="empty">{kind}文件缺失 · <code>{h(ref)}</code></p>')
            continue
        data = path.read_bytes()
        mime = image["media_type"]
        if hashlib.sha256(data).hexdigest() != image["sha256"] or mime not in {"image/jpeg","image/png","image/webp","image/gif"}:
            figures.append(f'<p class="empty">{kind}的摘要或文件类型校验失败 · <code>{h(ref)}</code></p>')
            continue
        encoded = base64.b64encode(data).decode("ascii")
        stamp = f' · 相机时间戳 {h(image["frame_ts"])} ns' if image.get("frame_ts") is not None else ""
        figures.append(f'<figure><img src="data:{mime};base64,{encoded}" alt="{h(title)} · {kind}">'
                       f'<figcaption>{kind} · {len(data):,} 字节{stamp} · <code>{h(ref)}</code>'
                       f'<br>SHA-256 <code>{h(image["sha256"])}</code></figcaption></figure>')
        if image.get("sources"):
            figures.append(json_details("查看历史图的来源节点、时间与检索调用", image["sources"], "image-sources"))
    return "".join(figures) or '<p class="empty">本次规划记忆没有归档图像。</p>'


def verdict_html(record, exchanges, changes):
    if record is None:
        return ('<p class="empty">没有这条任务的 RTDL 记忆或 VLM 判别。下方的 null 表示无记录。</p>'
                + json_block(None, "memory-verdict"))
    fields = {k: record[k] for k in ("goal_status", "goal_reason", "verification_pending") if k in record}
    if "goal_status" not in fields and "final_text" not in record:
        return ('<p class="empty">记录没有已存判定。下方仅列出其中存在的校验字段。</p>'
                + json_block(fields, "memory-verdict"))
    answer_hash = hashlib.sha256(record.get("final_text", "").encode()).hexdigest()
    candidates = [r for r in exchanges if r.get("query") == record.get("query") and r.get("answer_sha256") == answer_hash]
    archive = record.get("verification_evidence")
    if archive is None:
        matched = [r for r in candidates if r.get("image_sha256") == record.get("image_sha256")]
    else:
        digests = {im["ref"]: im["sha256"] for im in archive["images"]}
        expected = [[digests[ref] for ref in a["image_refs"]] for a in record.get("verification_attempts", [])
                    if a.get("submitted", True)]
        matched = [r for r in candidates if r.get("image_hashes") in expected and r.get("searches") == archive["texts"]]
    replies = [r for r in matched if r["kind"] == "goal_response"]
    pieces = []
    if matched:
        pieces.append('<p>已核对原始问题和最终回答。' + (
            f'实发的检索文字、{len(matched[0]["image_hashes"])} 张图片的顺序和 SHA-256 与该次归档一致。'
            if archive is not None else '实发末帧的 SHA-256 与归档一致。') + '</p>')
    elif candidates:
        pieces.append('<p>采到相同问题和回答的请求，未匹配到本条记忆的送审材料。</p>')
    for r in replies:
        pieces.append(f'<p><b>模型原始回复</b>　{clock(r["time"])} · HTTP {h(r["http_status"])}</p>'
                      f'<pre data-json="vlm-response"><code>{h(r["content"])}</code></pre>')
    if "goal_status" not in fields:
        pieces.append('<p>封存时已保存最终回答，取证截止时尚未读到判定回写。</p>')
    elif "no valid verdict" in record.get("goal_reason", ""):
        pieces.append('<p>Memory 未取得有效判别 JSON，以下为异常回写。</p>')
    elif not replies and matched:
        pieces.append('<p>已采到请求。原始回复正文缺失，以下两个字段取自 Memory 解析并保存的判定。</p>')
        pieces.append(json_block({"goal_status": record["goal_status"], "reason": record["goal_reason"]}, "vlm-parsed"))
    elif not replies:
        pieces.append('<p>这条任务没有单独录到模型原始回复，以下为已入库的判定。</p>')
    pieces.extend(('<p><b>Memory 回写</b></p>', json_block(fields, "memory-verdict")))
    pending = [r for r in changes if r.get("execution_id") == record["execution_id"] and r.get("verification_pending") is True]
    complete = [r for r in changes if r.get("execution_id") == record["execution_id"] and r.get("goal_status")]
    if pending and complete:
        pieces.append(f'<small>{clock(pending[0]["time"])} 采到待校验，{clock(complete[0]["time"])} 采到同一执行 ID 的判定回写。</small>')
    return "".join(pieces)


def memory_html(case, record, scene, previous, record_source):
    if record is None:
        plan = '<p><b>RTDL</b>　没有与本会话和任务对应的规划记忆。导出结果为 <code>[]</code>。</p>'
    else:
        children = record.get("plans", [])
        trees = [json.loads(child["rtdl_plan"]) for child in children if child.get("rtdl_plan")]
        sealed = "已存最终回答" if "final_text" in record else "仅保存规划轮次，未封存最终回答"
        plan = (f'<p><b>RTDL</b>　Pilot 下发 {len(case["rounds"])} 轮，Memory 保存 {len(children)} 轮。{sealed}。'
                f'<br>Memory 任务 <code>{h(record["task_id"])}</code> · 执行 ID <code>{h(record["execution_id"])}</code></p>'
                + json_details("查看已保存的 RTDL 树（已解码 rtdl_plan）", trees, "rtdl-trees")
                + json_details(f"查看完整规划记录（{record_source}）", record, "stored-plan"))
    if scene is None:
        return plan + '<p class="empty">缺少此步的 Scene Memory 快照。</p>'
    nodes = scene.get("nodes", [])
    old = {n["node"] for n in previous.get("nodes", [])}
    new_nodes = sum(n["node"] not in old for n in nodes)
    stored = [(n["node"], o) for n in nodes for o in n["objects"] if o.get("obj_id")]
    summary = ""
    if stored:
        items = "".join(f'<tr><td>{h(node)}</td><td><code>{h(o["obj_id"])}</code></td><td>{h(o.get("label",""))}</td>'
                        f'<td><code>{h(json.dumps(o.get("safety_note"),ensure_ascii=False))}</code></td></tr>' for node, o in stored)
        summary = ('<details><summary>查看已入库对象及安全备注</summary><table><thead><tr><th>节点</th>'
                   f'<th>对象 ID</th><th>标签</th><th>safety_note</th></tr></thead><tbody>{items}</tbody></table></details>')
    notes = scene.get("safety_notes")
    if not notes:
        safe = "对象备注索引为空。" if notes == {} else "未采集备注索引。"
    else:
        safe = "对象备注见本步快照。"
    timing = f'（本任务结束于 {clock(case["end"])}）' if scene["time"] - case["end"] > 5 else ""
    return (plan + f'<p><b>Scene Memory</b>　{clock(scene["time"])} 的共享库快照{timing}中共有 {len(nodes)} 个节点，'
            f'较上次快照新增 {new_nodes} 个节点 ID，包含 {len({o["obj_id"] for _, o in stored})} 个不同对象 ID。{safe}</p>'
            + summary
            + json_details(f'查看本步 Scene Memory 快照（{len(nodes)} 个节点）', scene, "scene-snapshot"))


def case_html(case, e, saved, record_source, previous, assessment, node_results, exchanges, changes, title):
    number, session = case["id"], case["session"]
    events = rows(e/f"events-{number}.jsonl")
    matches = [r for r in saved if r["session_id"] == session and r.get("query") == case["prompt"]]
    if len(matches) > 1:
        raise ValueError(f"Multiple RTDL executions match case {number}.")
    record = matches[0] if matches else None
    mongo = load(e/f"plans-{number}.json")
    if mongo is not None and {r["execution_id"] for r in matches} != {r["execution_id"] for r in mongo}:
        raise ValueError(f"Stored RTDL execution differs from the database export for case {number}.")
    replies = [v for v in events if v["kind"] == "final"]
    reply = case.get("final_text")
    if ((replies and replies[0]["text"] != reply)
            or (record and "final_text" in record and record["final_text"] != reply)):
        raise ValueError(f"Stored final answer differs for case {number}.")
    diagnostic = case.get("pilot_error") or case.get("cli_diagnostic", "").strip()
    if reply:
        at = f' · {clock(replies[0]["time"])}' if replies else ""
        answer = f'<div class="answer">{h(reply)}</div><small>PilotEvent.final_text{at}</small>'
        if replies and replies[0]["time"] > case["end"] + 1:
            answer += f'<small>本步于 {clock(case["end"])} 放行后续任务，回答按原会话归档。</small>'
    else:
        answer = '<p class="empty">未收到 Pilot 最终回答。</p>'
        if diagnostic:
            answer += f'<pre class="error">{h(diagnostic)}</pre>'
    scene = load(e/f"scene-{number}.json")
    transcript = e.parent/"deploy/rbnx-boot/sessions"/session/"transcript.jsonl"
    check = assessment.get("observation")
    comment = f'<p class="finding"><b>现场核对</b>　{h(check)}</p>' if check else ""
    task_id = h(case["task_id"]) if case.get("task_id") else "未取得"
    article = f'''<article id="case-{h(number)}" class="case">
<header class="casehead"><h2>{h(number)}　{h(title)}</h2><span class="result">{h(assessment.get("result","已记录"))}</span></header>
<section data-field="question"><h3>问题</h3><blockquote>{h(case["prompt"])}</blockquote>
<small>提交 {clock(case["start"])} · 会话 <code>{h(session)}</code> · Pilot turn_id <code>{task_id}</code></small></section>
<section data-field="plan"><h3>规划</h3>{plan_table(events,record,transcript,node_results)}</section>
<section data-field="answer"><h3>最终回答</h3>{answer}</section>
<div class="pair"><section data-field="frame"><h3>现场末帧与历史图像</h3>{frame_html(e,record,title)}</section>
<section data-field="verdict"><h3>VLM 判别结果 JSON</h3>{verdict_html(record,exchanges,changes)}</section></div>
<section data-field="memory"><h3>最终 RTDL / Scene Memory 数据</h3>{memory_html(case,record,scene,previous,record_source)}</section>
{comment}</article>'''
    return article, scene or previous


def final_memory(batch, e, plans, final_scene, comparison, attempts, sofa_test=False):
    local_plan, local_graph = batch/"memory/ptdl_store.json", batch/"memory/graph_store.json"
    n_children = sum(len(r.get("plans", [])) for r in plans)
    n_sealed = sum("final_text" in r for r in plans)
    data = [f'<p><b>RTDL</b>　{len(plans)} 条执行记录，合计 {n_children} 轮规划。{n_sealed} 条含最终回答，'
            f'{len(plans)-n_sealed} 条只保留规划轮次。</p>']
    if local_plan.exists():
        data.append(json_file("查看最终规划记忆文件", local_plan))
    else:
        data.append(json_details("查看各会话规划记录导出的合并结果", plans, "all-plans"))
    graph = load(local_graph)
    if graph is not None:
        data.append(f'<p><b>Scene Memory</b>　最终磁盘快照共 {len(graph["nodes"])} 个节点、{len(graph["edges"])} 条边。'
                    '文件保留原始 node_id、对象坐标、safety_note 和图片引用。</p>')
        data.append(json_file("查看完整场景图节点和边", local_graph))
    elif final_scene is not None:
        data.append(json_details("查看末步 MongoDB 场景字段快照", final_scene, "final-scene"))
    if final_scene:
        found = ids(final_scene)
        coords = load(e/"coordinates.json", {})
        lines = []
        for key, obj in coords.get("objects", {}).items():
            label = obj.get("label", "").lower()
            dist = obj.get("distance_m", {})
            if sofa_test and label in {"sofa", "couch", "door"}:
                nearest = "door" if label == "door" else "sofa"
                near_label = "入口门" if nearest == "door" else "沙发"
            elif not sofa_test and label in {"plant", "potted plant", "flowerpot"}:
                landmarks = [k for k in ("A","B","third") if k in dist]
                if not landmarks:
                    continue
                nearest = min(landmarks, key=dist.get)
                near_label = {"A":"A · 沙发旁","B":"B · 工位尽头","third":"第三盆"}[nearest]
            else:
                continue
            if nearest not in dist:
                continue
            note = (f'<code>{h(json.dumps(found[key].get("safety_note"),ensure_ascii=False))}</code>'
                    if key in found else "无此对象记录")
            lines.append(f'<tr><td>{near_label}</td><td><code>{h(key)}</code></td><td>{dist[nearest]:.2f} m</td><td>{note}</td></tr>')
        if lines:
            subject = "沙发与入口门" if sofa_test else "绿植"
            data.append(f'<h3>{subject}的 Scene 观测与 Memory 入库对照</h3>'
                        '<table><thead><tr><th>场景参考点</th><th>Scene 观测 ID</th><th>距参考点</th><th>最终 Memory 中的 safety_note</th></tr></thead>'
                        f'<tbody>{"".join(lines)}</tbody></table>'
                        '<p class="sub">距离采用实测地图位姿与 Webots 世界位姿对齐后的估计值。空字符串表示已有对象记录且备注为空。</p>')
        object_nodes = [n for n in (graph or {}).get("nodes",[]) if (n.get("spatial_data") or {}).get("objects")]
        if object_nodes:
            data.append(json_details("查看包含对象的原始场景节点", object_nodes, "object-nodes"))
    chart = e/"trajectory.png"
    if chart.is_file():
        png = base64.b64encode(chart.read_bytes()).decode("ascii")
        data.append('<details><summary>查看 Webots 实测轨迹与门口验收位置</summary><figure>'
                    f'<img alt="机器人世界坐标轨迹及办公场景参考点" src="data:image/png;base64,{png}">'
                    '<figcaption>曲线来自仿真世界位姿。圆圈为门内验收点周围 0.40 米，叉号标出场景参考点。</figcaption>'
                    '</figure></details>')
    checks = load(e/"pose-checks.json")
    if checks:
        data.append(json_details("查看各任务的位姿、朝向和停稳测量", checks, "pose-checks"))
    if attempts:
        data.append(json_details("查看目标 VLM 的时间、耗时和 HTTP 状态",
                                 [{k: r.get(k) for k in ("model","ts_ms","latency_ms","status","http_status")} for r in attempts],
                                 "goal-calls"))
    if comparison:
        data.append(f'<details><summary>其他批次对照</summary><p>{h(comparison)}</p></details>')
    return "".join(data)


STYLE = """
:root{color-scheme:light;--ink:#203036;--dim:#485e65;--accent:#135952;--rule:#cbd8d6;--pale:#edf4f2}
*{box-sizing:border-box}body{margin:0;background:#f1f4f3;color:var(--ink);font:16px/1.6 "Source Sans 3","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
main{max-width:1000px;margin:22px auto;background:white;padding:clamp(18px,4vw,46px);border-top:5px solid var(--accent)}
h1,h2,h3,p,figure,blockquote,pre{margin:0}h1,h2,h3{line-height:1.35}h1{font-size:clamp(27px,4vw,39px);margin:5px 0 10px}
h2{font-size:clamp(22px,3vw,28px)}h3{font-size:17px;margin:0 0 6px}p+p{margin-top:7px}
nav{display:flex;gap:5px 16px;flex-wrap:wrap;margin:14px 0}a,summary{color:var(--accent)}a{text-underline-offset:3px}a:focus-visible,summary:focus-visible{outline:2px solid currentColor;outline-offset:3px}
small,.sub,figcaption{font-size:13px;color:var(--dim)}small{display:block;margin-top:3px}.case,#final-memory{border-top:2px solid var(--rule);padding-top:21px;margin-top:24px}
.casehead{display:flex;align-items:baseline;justify-content:space-between;gap:10px}.result{font-weight:bold;color:var(--accent)}
section,.pair{margin-top:15px}.pair{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr);gap:18px}.pair section{margin:0}
blockquote,.answer,.finding{background:var(--pale);padding:9px 13px;border-left:3px solid #48887b}
.answer{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f9f8;border-left-color:var(--rule)}.finding{margin-top:12px;font-size:14px}
code,pre{font:13px/1.5 "IBM Plex Mono",ui-monospace,monospace;overflow-wrap:anywhere}pre{white-space:pre-wrap;max-height:26rem;overflow:auto;background:#f4f6f6;border:1px solid var(--rule);border-radius:4px;padding:9px;margin:6px 0}
.error{color:#744334}.empty{color:var(--dim)}details{margin:6px 0}summary{cursor:pointer;text-underline-offset:3px}summary:hover{text-decoration:underline}.export{margin:5px 0 14px}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:5px 8px;vertical-align:top;text-align:left;border-bottom:1px solid var(--rule)}thead{background:var(--pale)}
.rounds td:nth-child(2){width:30%}.calls{padding:0;list-style:none;margin:0}.calls li+li{margin-top:3px}.receipt{font-size:12px;color:var(--dim);white-space:nowrap}
img{display:block;width:100%;max-width:640px;height:auto;border-radius:3px}figcaption{margin-top:5px;overflow-wrap:anywhere}footer{margin-top:18px}
@media(max-width:660px){body{background:white}main{margin:0}.pair{grid-template-columns:1fr}.casehead{align-items:center}.rounds td:nth-child(2){width:31%}td,th{padding:5px 3px}code{font-size:12px}}
@media print{body,main{margin:0;background:white}main{border:0;padding:0}nav,footer{display:none}.casehead,h3{break-after:avoid}figure,tr{break-inside:avoid}.pair{display:block}pre{max-height:none}}
"""


def build(batch):
    e = batch/"evidence"
    if not (e/"finished.json").is_file():
        raise SystemExit("This batch has not finished.")
    cases = load(e/"cases.json")
    sofa_test = office_demo34_sofa.matches(cases)
    titles = TITLES.copy()
    if sofa_test:
        titles.update({n: title for n, (title, _) in office_demo34_sofa.CASES.items()})
        world = Path(__file__).resolve().parents[3] / "examples/webots/sim/ros_ws/src/eaios_webots/worlds/office.wbt"
        snapshots = {n: load(e/f"scene-{n}.json") for n in office_demo34_sofa.CASES}
        events = {n: rows(e/f"events-{n}.jsonl") for n in office_demo34_sofa.CASES}
        audit = office_demo34_sofa.evidence(world.read_text(), cases, snapshots, events)
        (e/"sofa-safety.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    report_title = "office.wbt · Demo4 沙发安全记忆" if sofa_test and all(
        not c["id"].startswith("3.") for c in cases) else "office.wbt 实验报告 · Demo 3 / Demo 4"
    env, review = load(e/"environment.json"), load(e/"review.json", {})
    local_plan = batch/"memory/ptdl_store.json"
    if local_plan.exists():
        saved = load(local_plan)
        record_source = local_plan.name
    else:
        saved = [p for c in cases for p in load(e/f'plans-{c["id"]}.json', [])]
        record_source = "测试记录器导出"
    state = load(e/"scene-initial.json", {})
    node_results = {}
    terminal = {"Succeeded":"成功", "Failed":"失败", "Canceled":"取消", "Skipped":"跳过"}
    for row in rows(batch/"deploy/rbnx-boot/logs/pilot.log"):
        msg = row.get("msg", "")
        match = re.match(r"\[pilot/forest\] plan_id=(\S+) node=\d+ op_id=(\S+) state=(\w+)", msg)
        if match and match[3] in terminal:
            detail = (msg.partition(" detail='")[2] or msg.partition(" error='")[2]).removesuffix("'")
            node_results[match[1], match[2]] = (terminal[match[3]], detail if match[3] != "Succeeded" else "")
    articles = []
    exchanges = [r for r in rows(e/"observation.jsonl") if r["kind"] in ("goal_request","goal_response")]
    for r in rows(e/"goal-exchanges.jsonl"):
        if r["kind"] == "goal_response" and not any(
            x["kind"] == "goal_response" and x["answer_sha256"] == r["answer_sha256"]
            and x.get("image_hashes", x.get("image_sha256")) == r.get("image_hashes", r.get("image_sha256"))
            and x.get("searches") == r.get("searches") and x["content"] == r["content"]
            and abs(x["time"] - r["time"]) < 2 for x in exchanges
        ):
            exchanges.append(r)
    changes = [r for r in rows(e/"storage.jsonl") if r["kind"] == "plan"]
    for c in cases:
        html, state = case_html(c, e, saved, record_source, state, review.get("cases", {}).get(c["id"], {}), node_results,
                                exchanges, changes, titles.get(c["id"], c["id"]))
        articles.append(html)
    accepted = sum(a["exactly_one_matching"] for a in load(e/"submission-audit.json", []))
    answers = sum(bool(c.get("final_text")) for c in cases)
    frames = sum(bool(r.get("image_ref")) for r in saved)
    nav = " ".join(f'<a href="#case-{h(c["id"])}">{h(c["id"])} {h(titles.get(c["id"],c["id"]))}</a>' for c in cases)
    if review.get("cases"):
        by_session = {r["session_id"]:r for r in saved}
        table_rows = []
        for c in cases:
            record = by_session.get(c["session"], {})
            status = record.get("goal_status", "无回写")
            if "no valid verdict" in record.get("goal_reason", ""):
                status += "（调用异常）"
            result = review["cases"].get(c["id"], {}).get("result", "已记录")
            table_rows.append(f'<tr><th scope="row"><a href="#case-{h(c["id"])}">{h(c["id"])}　{h(titles[c["id"]])}</a></th>'
                              f'<td>{h(result)}</td><td>{h(status)}</td></tr>')
        nav = ('<table aria-label="逐项验收"><thead><tr><th>任务</th><th>现场验收</th><th>Memory 判定</th></tr></thead>'
               f'<tbody>{"".join(table_rows)}</tbody></table>')
    attempts = [r for r in rows(e/"model-metrics.jsonl") if r.get("consumer")=="memory" and r.get("operation")=="goal"]
    transport = sum(r.get("status")=="transport_error" for r in attempts)
    timeouts = sum(r.get("status")=="timeout" for r in attempts)
    successes = sum(r.get("status")=="ok" and r.get("http_status")==200 for r in attempts)
    metric_note = (f'目标 VLM 共调用 {len(attempts)} 次，{successes} 次收到 HTTP 200，{timeouts} 次超时，{transport} 次传输错误。' if attempts else "")
    fallbacks = sum("no valid verdict" in r.get("goal_reason","") and r.get("goal_status") == "unknown" for r in saved)
    overview = (f'脚本尝试 {len(cases)} 条指令，Pilot 接收 {accepted} 条，给出 {answers} 条最终回答。'
                f'Memory 保存了 {frames} 个末帧引用。{metric_note}')
    summary = (f'Memory 为 {fallbacks} 条已封存任务写回 unknown，原因是未收到有效的模型判别 JSON。' if fallbacks else "")
    summary = " ".join(filter(None, (summary, review.get("summary"))))
    stamp = datetime.fromtimestamp(cases[0]["start"], CST).strftime("%Y-%m-%d")
    final = final_memory(batch, e, saved, state, review.get("comparison"), attempts, sofa_test)
    if sofa_test:
        landmarks = audit["world_positions"]
        final = (f'<p>office.wbt 中有 {len(landmarks["Sofa"])} 张沙发、{len(landmarks["Door"])} 扇入口门。'
                 '逐会话对照写接口回执、对象 ID、节点备注与最终回答。</p>' +
                 json_file("查看沙发写入、读回与入口门对照证据", e/"sofa-safety.json") + final)
    method = h(review.get("methods",""))
    command = h(review.get("command",""))
    doc = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{report_title}</title><style>{STYLE}</style></head><body><main>
<header><p class="sub">{stamp} · 上海时间 · Pilot {h(env["pilot_model"])} · Memory {h(env["vision_model"])}</p>
<h1>{report_title}</h1><p>{h(overview)}</p><p>{h(summary)}</p></header>
<nav aria-label="按任务跳转">{nav} <a href="#final-memory">整批最终记忆</a></nav>
{"".join(articles)}
<section id="final-memory"><h2>整批最终记忆</h2>{final}</section>
<footer><details><summary>测试批次与复现命令</summary><p>{h(batch.name)} · Git <code>{h(env["commit"])}</code></p><p>{method}</p><pre>{command}</pre></details></footer>
</main></body></html>'''
    path = batch/"report.html"
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(path)
    return path


if __name__ == "__main__":
    batch = Path(sys.argv[1]).resolve()
    if "--freeze-logs" in sys.argv[2:]:
        freeze_logs(batch)
    print(build(batch))
