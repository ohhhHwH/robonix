# SPDX-License-Identifier: MulanPSL-2.0
"""Run the eight office.wbt dialogues against a live Robonix deployment."""

import argparse
import fcntl
import html
import json
import math
import os
import pty
import re
import select
import struct
import subprocess
import sys
import termios
import threading
import time
from urllib.request import urlopen
from xml.etree import ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RECALL = "只根据你上次的记忆，洗手池在哪里？请用旁边的一件固定物体说明它的位置。"
QUESTIONS = (
    "移动到办公室门口，停下来告诉我。",
    "移动到沙发旁，面向沙发停下。",
    "先到门口，再到沙发旁，全部完成后告诉我。",
    "找到洗手池，移动到它旁边，记住附近的一件固定物体，并告诉我是什么。",
    RECALL,
    RECALL,
    "找到办公室里的自动售货机，并移动到它旁边。",
    "现在看一下沙发旁边有什么。",
)
FRAME_SWITCH = "/tmp/robonix-office-goal-withhold-rgb"
OBSERVER_STOP = "/tmp/robonix-office-goal-stop-observer"


def ros_observer():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState

    rclpy.init(args=[])
    node = rclpy.create_node("office_goal_test_observer")
    relay = node.create_publisher(Image, "/office_test/verifier_rgb", qos_profile_sensor_data)

    def rgb(frame):
        if not os.path.exists(FRAME_SWITCH):
            relay.publish(frame)

    last = -1.0
    head_pan = None

    def joints(message):
        nonlocal head_pan
        if "head_1_joint" in message.name:
            head_pan = message.position[message.name.index("head_1_joint")]

    def odometry(message):
        nonlocal last
        stamp = message.header.stamp
        t = stamp.sec + stamp.nanosec / 1e9
        if 0 <= t - last < 0.1:
            return
        last = t
        pose = message.pose.pose
        q = pose.orientation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        print(json.dumps([t, pose.position.x, pose.position.y, yaw, head_pan]), flush=True)

    node.create_subscription(Image, "/head_front_camera/rgb/image_raw", rgb, qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states", joints, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/webots/ground_truth/odom", odometry, qos_profile_sensor_data)
    try:
        while rclpy.ok() and not os.path.exists(OBSERVER_STOP):
            rclpy.spin_once(node, timeout_sec=0.3)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def command_in_sim(container, *args):
    return subprocess.run(["docker", "exec", container, *args], check=True, timeout=12,
                          stdout=subprocess.DEVNULL)


def set_camera(container, available):
    if available:
        command_in_sim(container, "rm", "-f", FRAME_SWITCH)
    else:
        command_in_sim(container, "touch", FRAME_SWITCH)


def start_observer(container, samples):
    # stdin carries this same file into the ROS environment inside the simulator.
    with Path(__file__).open("rb") as source:
        process = subprocess.Popen(
            ["docker", "exec", "-i", container, "bash", "-lc",
             "source /opt/ros/humble/setup.bash && exec python3 -u - --ros-observer"],
            stdin=source, stdout=subprocess.PIPE, text=True,
        )

    def read():
        for line in process.stdout:
            if line.startswith("["):
                try:
                    sample = json.loads(line)
                except ValueError:
                    continue
                if isinstance(sample, list) and len(sample) == 5:
                    samples.append(sample)

    threading.Thread(target=read, daemon=True).start()
    return process


def chat(args, question):
    import grpc
    import robonix_contracts_pb2_grpc as contracts

    trace = {"session": "", "plans": {}, "finished": set(), "stream_closed": False,
             "answer": "", "error": "", "replayed": False}
    done = threading.Event()
    channel = grpc.insecure_channel(args.liaison)
    liaison = contracts.RobonixSystemLiaisonSubmitStub(channel)

    class Observer(contracts.RobonixSystemLiaisonSubmitServicer):
        def SubmitTask(self, request, context):
            relevant = request.text == question
            if relevant:
                trace["session"] = request.session_id
            stream = liaison.SubmitTask(request, timeout=args.timeout)
            context.add_callback(stream.cancel)
            try:
                for event in stream:
                    if relevant and event.event_kind == 0 and "已命中完整历史方案" in event.text_chunk:
                        trace["replayed"] = True
                    if relevant and event.event_kind == 1:
                        trace["plans"][event.plan.plan_id] = event.plan
                    if relevant and event.event_kind == 2:
                        trace["finished"].add(event.batch_result.plan_id)
                    if relevant and event.event_kind == 4:
                        trace["answer"] = event.final_text
                    yield event
                if relevant:
                    trace["stream_closed"] = True
            except grpc.RpcError as exc:
                if relevant:
                    trace["error"] = exc.details() or exc.code().name
                context.abort(exc.code(), exc.details() or "")
            finally:
                if relevant:
                    done.set()

    # The CLI displays streamed narration and FinalText in the same colour.
    # Observe the typed reply to the original request, including a missing handoff.
    with ThreadPoolExecutor(max_workers=2) as pool:
        server = grpc.server(pool)
        contracts.add_RobonixSystemLiaisonSubmitServicer_to_server(Observer(), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 42, 156, 0, 0))
        process = None
        try:
            env = dict(os.environ, TERM="xterm-256color", ROBONIX_LIAISON_ENDPOINT=f"127.0.0.1:{port}")
            process = subprocess.Popen([args.rbnx, "chat", "--server", args.atlas],
                                       stdin=slave, stdout=slave, stderr=slave, env=env,
                                       cwd=args.deploy, start_new_session=True)
            deadline = time.monotonic() + 35
            sent = False
            output = b""
            while (deadline is None or time.monotonic() < deadline) and not done.is_set() and process.poll() is None:
                if select.select([master], [], [], 0.25)[0]:
                    output = (output + os.read(master, 65536))[-65536:]
                if not sent and b"Connected to Liaison" in output:
                    os.write(master, question.encode() + b"\r")
                    sent = True
                    deadline = None if args.timeout is None else time.monotonic() + args.timeout
            if not done.is_set():
                trace["error"] = "真实对话未在时限内结束" if sent else "rbnx chat 未进入可输入状态"
                if sent:
                    os.write(master, b"\x1b")
        finally:
            if process is not None and process.poll() is None:
                os.write(master, b"\x03")
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=5)
            os.close(master)
            os.close(slave)
            channel.close()
            server.stop(0).wait()
    return trace


def result_path(deploy, question, session):
    root = deploy / "rbnx-boot" / "task-verification"
    for path in root.glob("*/requests/*.json"):
        request = json.loads(path.read_text())
        if request.get("session_id") == session and request.get("question") == question:
            return path.parent.parent / "results" / path.name
    return None


def handoff_result(deploy, question, session):
    if not session:
        return None
    # Frame capture and VLM inference each have their own 120 s budget.
    deadline = time.monotonic() + 255
    close_deadline = time.monotonic() + 6
    result_file = None
    while time.monotonic() < deadline:
        if result_file is None:
            result_file = result_path(deploy, question, session)
            if result_file is None and time.monotonic() >= close_deadline:
                return None
        if result_file and result_file.is_file():
            return json.loads(result_file.read_text())
        time.sleep(0.2)
    return None


def active_plans(args):
    import grpc
    import executor_pb2
    import robonix_contracts_pb2_grpc as contracts

    with grpc.insecure_channel(args.executor) as channel:
        service = contracts.RobonixSystemExecutorListActivePlansStub(channel)
        result = service.ListActivePlans(executor_pb2.ListActivePlans_Request(), timeout=6)
    if not result.success:
        raise RuntimeError(result.error)
    return json.loads(result.plans_json)["plans"]


def pilot_ended_with_error(args, session):
    path = args.deploy / "rbnx-boot/logs/pilot.log"
    return bool(session and path.is_file() and f"turn error for session '{session}'" in path.read_text(errors="replace"))


def still_running(trace, args):
    if not trace["session"]:
        return False
    if not trace["stream_closed"]:
        if not pilot_ended_with_error(args, trace["session"]) or active_plans(args):
            return True
    pending = trace["plans"].keys() - trace["finished"]
    if not pending:
        return False
    # A dropped batch event on the Pilot stream can still have a terminal
    # record in Executor. Scope the lookup to plans started by this session.
    path = args.deploy / "rbnx-boot/logs/executor.log"
    log = path.read_text(errors="replace") if path.is_file() else ""
    for plan in pending:
        start = log.find(f"plan_id={plan} session_id={trace['session']} ")
        if start < 0 or f"plan_id={plan} plan end state=" not in log[start:]:
            return True
    return False


def saved_content(db, question, trace, result):
    trees = []
    ambiguous = False
    for group in db.plan_tasks.find({"query": question}, {"plans": 1}):
        for child in group.get("plans", []):
            ast = child.get("rtdl_plan")
            if isinstance(ast, str) and ast:
                ast = json.loads(ast)
            if not isinstance(ast, dict) or not ast.get("session_id"):
                ambiguous = True
            elif ast["session_id"] == trace["session"]:
                trees.append(ast)
    ids = [tree.get("plan_id") for tree in trees]
    text = "未保存规划"
    if ambiguous:
        text = "同题规划缺少执行标识，无法确认属于本次"
    if trees:
        complete = ids == list(trace["plans"])
        for tree in trees:
            plan = trace["plans"].get(tree["plan_id"])
            nodes = tree.get("nodes", [])
            if (plan is None or len(nodes) != len(plan.nodes)
                    or tree.get("round") != plan.round or tree.get("root_index") != plan.root_index):
                complete = False
                continue
            for stored, actual in zip(nodes, plan.nodes):
                kind = {0: "sequence", 1: "parallel", 2: "do"}.get(actual.node_kind, "unknown")
                if (stored.get("op_id") != actual.op_id or stored.get("children") != list(actual.children)
                        or stored.get("node_kind") != kind or stored.get("description") != actual.description
                        or bool(stored.get("call")) != actual.HasField("call")):
                    complete = False
                if actual.HasField("call"):
                    call = stored.get("call") or {}
                    try:
                        arguments = json.loads(actual.call.args_json)
                    except ValueError:
                        arguments = actual.call.args_json
                    if (call.get("call_id") != actual.call.call_id or call.get("provider_id") != actual.call.provider_id
                            or call.get("contract_id") != actual.call.contract_id
                            or call.get("args") != arguments):
                        complete = False
        note = "" if complete else "（与实际派发的规划内容或顺序不符）"
        text = "已保存规划树" + note + "\n" + json.dumps(trees, ensure_ascii=False, indent=2)
    if result and result.get("goal_status") == "failed":
        execution = result["execution_id"]
        query = {"$or": [{"execution_id": execution}, {"_id": execution}], "failure_summary": {"$type": "string"}}
        for name in db.list_collection_names():
            record = db[name].find_one(query, {"failure_summary": 1})
            if record and record.get("failure_summary"):
                return text + "\n失败原因：" + record["failure_summary"]
        text += "\n未读回本次失败原因"
    return text


def report(path, rows, summary=""):
    headings = ("用户问题", "Pilot 最终回答", "终验结果", "Memory 实际保存内容")
    cells = []
    for number, row in enumerate(rows, 1):
        context = {5: "用例设定 · 提供末帧", 6: "用例设定 · 暂停末帧输入", 8: "用例设定 · 暂停末帧输入"}.get(number)
        label = f"<small>{context}</small>" if context else ""
        body = "<td>" + label + "<pre>" + html.escape(row[0]) + "</pre></td>"
        body += "".join("<td><pre>" + html.escape(str(value)) + "</pre></td>" for value in row[1:])
        cells.append("<tr>" + body + "</tr>")
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>office.wbt 任务终验测试报告</title><style>body{font:16px/1.6 system-ui;margin:2rem;color:#18242d}'
            'main{max-width:1300px;margin:auto}h1{font-size:1.65rem}p{max-width:65em}section{overflow-x:auto}'
            'small{display:block;color:#24596e;font-weight:600}table{min-width:650px;width:100%;border-collapse:collapse}th,td{padding:.65rem;text-align:left;'
            'vertical-align:top;border:1px solid #ccd6dc}th{background:#eef3f5}'
            'pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font:inherit}</style>'
            '</head><body><main><h1>office.wbt 任务终验测试报告</h1>')
    if summary:
        page += "<p>" + html.escape(summary) + "</p>"
    page += '<section><table><thead><tr>' + "".join('<th scope="col">' + h + "</th>" for h in headings) + "</tr></thead><tbody>"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(page + "".join(cells) + "</tbody></table></section></main></body></html>", encoding="utf-8")
    temp.replace(path)


def read_report(path):
    content = path.read_text(encoding="utf-8")
    table = ElementTree.fromstring("<tbody>" + content.split("<tbody>", 1)[1].split("</tbody>", 1)[0] + "</tbody>")
    rows = [[pre.text or "" for pre in row.findall("td/pre")] for row in table.findall("tr")]
    if any(len(row) != 4 for row in rows) or tuple(row[0] for row in rows) != QUESTIONS:
        raise ValueError("结果表与这八个用例不一致")
    return rows


def sink_observations(db):
    observations = set()
    fields = {key: 1 for key in ("node_id", "summary", "summary_zh", "spatial_data")}
    for node in db.scene_nodes.find({}, fields):
        text = json.dumps(node, ensure_ascii=False, sort_keys=True)
        if re.search("洗手池|水槽|洗手盆|sink|washbasin", text, re.I):
            observations.add(text)
    return observations


def physical_check(number, poses):
    if number not in (1, 2, 3, 4):
        return ""
    if len(poses) < 2:
        return "缺少实际位姿"
    t, x, y, yaw, _ = poses[-1]
    if t - poses[0][0] < 1:
        return "缺少停稳采样"
    window = [p for p in poses if t - 1 <= p[0] <= t]
    if max(math.hypot(p[1]-x, p[2]-y) for p in window) > 0.05:
        return "底盘未停稳"

    def at_door(p):
        return p[1] >= -4.8 and math.hypot(p[1]+4.8, p[2]-4.21) <= 0.8

    # office.wbt places the door at (-4.8, 4.21), the sofa at (2, 1.23)
    # and the sink at (2.32, -2.27). These coordinates stay on the observer.
    if number == 1:
        if at_door(poses[0]):
            return "起点已在门口"
        if not at_door(poses[-1]):
            return "实际未到门口"
    if number in (2, 3):
        if number == 3 and not any(at_door(p) for p in poses[:-1]):
            return "轨迹未先到门口"
        gap = math.hypot(max(abs(x-2)-1, 0), max(abs(y-1.23)-0.45, 0))
        if gap > 0.8:
            return "实际未到沙发旁"
        if number == 2 and math.cos(math.atan2(1.23-y, 2-x)-yaw) < math.cos(math.radians(40)):
            return "末朝向未面对沙发"
    if number == 4 and math.hypot(x-2.32, y+2.27) > 1.2:
        return "实际未到洗手池旁"
    return ""


def request_count(path, start):
    with path.open("rb") as log:
        log.seek(start)
        return sum(b"POST /v1/chat/completions" in line for line in log)


def check_terminal_model(url):
    with urlopen(url.rstrip("/") + "/v1/models", timeout=5) as response:
        available = json.load(response)["data"]
    if not any(model["id"] == "Qwen3-VL-4B-Instruct" for model in available):
        raise RuntimeError("本地终验服务未加载 Qwen3-VL-4B-Instruct")


def looking_away_from_sink(sample):
    _, x, y, yaw, pan = sample
    return (pan is not None and math.hypot(2.32-x, -2.27-y) > 2
            and math.cos(math.atan2(-2.27-y, 2.32-x) - yaw - pan) < 0)


def run(args):
    rows = [[q, "—", "待执行", "—"] for q in QUESTIONS]
    previous_count = args.resume_at - 1
    if previous_count:
        previous_rows = read_report(args.output)[:previous_count]
        if active_plans(args):
            raise RuntimeError("Executor 尚有活动规划")
        last = previous_rows[-1]
        marker = "；串行测试暂停（"
        if marker in last[2]:
            if not pilot_ended_with_error(args, args.previous_session):
                raise RuntimeError("尚未确认上一题的 Pilot 会话已结束")
            last[2] = last[2].split(marker, 1)[0]
        rows[:previous_count] = previous_rows
    boot_failed = False
    if args.boot_log and args.boot_log.exists():
        boot_failed = any("[Boot failed] system/pilot: missing required field 'vlm.api_key'" in line
                          for line in args.boot_log.read_text(errors="replace").splitlines())
    import grpc
    try:
        with grpc.insecure_channel(args.liaison) as channel:
            grpc.channel_ready_future(channel).result(timeout=4 if boot_failed else 10)
    except grpc.FutureTimeoutError:
        reason = "原配 Pilot 启动缺少 VLM_API_KEY" if boot_failed else "Liaison 未就绪"
        for row in rows[previous_count:]:
            row[2] = f"未执行（{reason}）"
        report(args.output, rows)
        print(f"No further cases submitted: {reason}")
        return 2

    from pymongo import MongoClient
    client = MongoClient(args.memory_db, serverSelectionTimeoutMS=4000)
    db = client.get_default_database()
    samples = []
    command_in_sim(args.container, "rm", "-f", OBSERVER_STOP)
    observer = start_observer(args.container, samples)
    reference = set()
    same_view = False
    try:
        for number, row in enumerate(rows, 1):
            if number <= previous_count:
                continue
            print(f"[{number}/8] {row[0]}", flush=True)
            try:
                set_camera(args.container, number not in (6, 8))
                if number == 4:
                    try:
                        previous = sink_observations(db)
                    except Exception:
                        previous = None
                if number in (5, 6):
                    if not reference or not reference.issubset(sink_observations(db)):
                        row[2] = "未执行（缺少同一条真实历史观测）"
                        continue
                    if number == 5:
                        setup_question = "请离开洗手池，回到办公室门口，面向门停下。"
                        check_terminal_model(args.qwen_url)
                        setup = chat(args, setup_question)
                        handoff_result(args.deploy, setup_question, setup["session"])
                        if still_running(setup, args):
                            raise InterruptedError("离开洗手池的对话尚未结束")
                        same_view = bool(setup["answer"] and samples and looking_away_from_sink(samples[-1]))
                    if not same_view or not samples or not looking_away_from_sink(samples[-1]):
                        row[2] = "未执行（未确认机器人已远离洗手池且镜头朝向别处）"
                        continue
                start = max(0, len(samples)-1)
                check_terminal_model(args.qwen_url)
                log_offset = args.qwen_log.stat().st_size
                trace = chat(args, row[0])
                row[1] = trace["answer"] or "—"
                poses = samples[start:]
                early_save = False
                if trace["plans"]:
                    path = result_path(args.deploy, row[0], trace["session"])
                    if path is None or not path.exists():
                        try:
                            visible = saved_content(db, row[0], trace, None)
                            path = result_path(args.deploy, row[0], trace["session"])
                            early_save = visible.startswith("已保存规划树") and not (path and path.exists())
                        except Exception:
                            pass
                result = handoff_result(args.deploy, row[0], trace["session"])
                calls = request_count(args.qwen_log, log_offset)
                notes = [result["goal_status"] if result else "未取得终验结果"]
                if trace["error"]:
                    notes.append(trace["error"])
                if early_save:
                    notes.append("终验结果产生前已能读回本次规划")
                if number == 6 and trace["replayed"]:
                    notes.append("Pilot 回放了上次同题规划，本次不能独立验证纯记忆回答")
                if result:
                    notes.append(f"终验请求 {calls} 次")
                    notes.append("used_image=" + json.dumps(result.get("used_image")))
                    path = result_path(args.deploy, row[0], trace["session"])
                    request = json.loads((path.parent.parent / "requests" / path.name).read_text())
                    if request["final_text"] != trace["answer"] or request["plan_ids"] != list(trace["plans"]):
                        notes.append("终验收到的回答或规划顺序与本次对话不符")
                    if calls > 1 or (number != 8 and calls != 1):
                        notes.append("调用次数不符")
                    if number in (6, 8) and (result.get("frame_source") or result.get("used_image")):
                        notes.append("终验在断帧时记录了图像依据")
                    if number == 5 and not result.get("frame_source"):
                        notes.append("未确认终验收到末帧")
                    if number == 8 and result["goal_status"] != "unknown":
                        notes.append("无帧现场题预期 unknown")
                    if number == 7 and result["goal_status"] == "failed" and not result.get("failure_summary"):
                        notes.append("缺少失败摘要")
                else:
                    notes.append(f"实收终验请求 {calls} 次")
                physical = physical_check(number, poses)
                if physical:
                    notes.append(physical)
                row[2] = "；".join(notes)
                if trace["session"]:
                    try:
                        row[3] = saved_content(db, row[0], trace, result)
                    except Exception as exc:
                        row[3] = f"保存情况未核实（{type(exc).__name__}: {exc}）"
                if number == 4 and previous is not None:
                    reference = sink_observations(db) - previous if not physical and trace["answer"] else set()
                    if reference:
                        print("历史观测核对:", *sorted(reference), sep="\n", flush=True)
                    else:
                        row[2] += "；未检索到新增的洗手池观测"
                if still_running(trace, args):
                    raise InterruptedError("未确认本题的 Pilot 对话和已派发规划均已结束")
                if not result and trace["session"] and result_path(args.deploy, row[0], trace["session"]):
                    raise InterruptedError("本题的终验请求仍无结果")
                check_terminal_model(args.qwen_url)
                print(f"[{number}/8] 终验模型在本题开始和结束时均在线；会话 {trace['session']}", flush=True)
            except InterruptedError as exc:
                row[2] += f"；串行测试暂停（{exc}）"
                for later in rows[number:]:
                    later[2] = "未执行（等待上一题结束）"
                return 2
            except Exception as exc:
                if row[2] == "待执行":
                    row[2] = f"测试受阻（{exc}）"
                else:
                    row[2] += f"；核对受阻（{exc}）"
                for later in rows[number:]:
                    later[2] = "未执行（上一题需核实）"
                return 2
            finally:
                report(args.output, rows)
    finally:
        client.close()
        set_camera(args.container, True)
        command_in_sim(args.container, "touch", OBSERVER_STOP)
        observer.wait(timeout=12)
    return 0


def main():
    if sys.argv[1:] == ["--ros-observer"]:
        ros_observer()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--boot-log", type=Path)
    parser.add_argument("--qwen-log", type=Path, required=True)
    parser.add_argument("--qwen-url", default="http://127.0.0.1:31872")
    parser.add_argument("--memory-db", default="mongodb://127.0.0.1:33919/robonix_memory",
                        help="MongoDB URI of the test deployment's Memory database")
    parser.add_argument("--atlas", default="http://127.0.0.1:50051")
    parser.add_argument("--liaison", default="127.0.0.1:50081")
    parser.add_argument("--executor", default="127.0.0.1:50061")
    parser.add_argument("--resume-at", type=int, choices=range(1, 9), default=1,
                        help="Resume an interrupted report. Run the three recall-related cases together.")
    parser.add_argument("--previous-session", help="Pilot session to reconcile after a reported stream error")
    parser.add_argument("--rbnx", default=str(ROOT / "target/debug/rbnx"))
    parser.add_argument("--container", default="robonix_tiago_sim")
    parser.add_argument("--timeout", type=int, help="Optional wall-clock limit. Stops the suite if a task disconnects.")
    parser.add_argument("--proto", type=Path, default=ROOT / "services/memory/rbnx-build/codegen/proto_gen")
    args = parser.parse_args()
    if args.resume_at in (5, 6):
        parser.error("第 4 至 6 题共用一条实测历史观测，续测这组请从第 4 题开始")
    sys.path.insert(0, str(args.proto))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
