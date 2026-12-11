# SPDX-License-Identifier: MulanPSL-2.0
"""Read Webots ground truth and fingerprint this batch's Memory goal requests."""
import base64
import hashlib
import json
import math
import os
import socket
import struct
import sys
import threading
import time


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, time=time.time(), **fields), ensure_ascii=False), flush=True)


def fingerprint(body, questions):
    request = json.loads(body)
    messages = request.get("messages", [])
    if len(messages) != 2 or messages[0].get("role") != "system":
        return
    parts = messages[1]["content"]
    if not isinstance(parts, list) or not parts or parts[0].get("type") != "text":
        return
    pair = json.loads(parts[0]["text"])
    if not isinstance(pair, dict) or pair.get("query") not in questions or not isinstance(pair.get("final_text"), str):
        return
    hashes = []
    for part in parts:
        if part["type"] == "image_url":
            header, _, encoded = part["image_url"]["url"].partition(",")
            if not header.startswith("data:image/") or not header.endswith(";base64"):
                return
            hashes.append(hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest())
    return dict(model=request["model"], query=pair["query"], searches=pair.get("searches"),
                answer_sha256=hashlib.sha256(pair["final_text"].encode()).hexdigest(),
                image_hashes=hashes, image_sha256=hashes[0] if hashes else None)


def observe_goal_port(port, questions):
    # This is an opt-in loopback listener for the batch-owned inference server.
    # Retain replies only for this batch's recognized goal requests.
    flows, goals = {}, {}
    with socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM, socket.htons(0x0800)) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        sock.bind(("lo", 0))
        emit("goal_observer_ready", port=port)
        while True:
            pkt, addr = sock.recvfrom(131072)
            if addr[2] == socket.PACKET_OUTGOING or len(pkt) < 40 or pkt[9] != 6 or pkt[12:20] != b'\x7f\0\0\x01' * 2:
                continue
            tcp = (pkt[0] & 15) * 4
            src, dst, seq = struct.unpack_from("!HHI", pkt, tcp)
            data = pkt[tcp + (pkt[tcp+12] >> 4)*4:]
            if dst == port and data.startswith(b"POST "):
                goals.pop(src, None)
                flows[src, dst] = (seq, bytearray())
            if src == port and dst in goals and data.startswith(b"HTTP/1.1 "):
                flows[src, dst] = (seq, bytearray())
            flow = (src, dst)
            if flow not in flows:
                continue
            first, buf = flows[flow]
            offset = (seq - first) % (1 << 32)
            if offset <= len(buf):
                buf.extend(data[len(buf)-offset:])
            else:
                flows.pop(flow)
                continue
            header = buf.find(b"\r\n\r\n")
            if header >= 0:
                length = next((int(h.split(b":", 1)[1]) for h in buf[:header].lower().splitlines() if h.startswith(b"content-length:")), 0)
                if len(buf) >= header + 4 + length:
                    body = buf[header+4:header+4+length]
                    try:
                        if dst == port:
                            fields = fingerprint(body, questions)
                            if fields:
                                goals[src] = fields
                                emit("goal_request", **fields)
                        else:
                            fields = goals.pop(dst)
                            content = json.loads(body)["choices"][0]["message"]["content"]
                            if isinstance(content, str):
                                emit("goal_response", **fields, http_status=int(buf.split(None, 2)[1]), content=content)
                    except (ValueError, KeyError, IndexError, StopIteration, TypeError):
                        pass
                    flows.pop(flow)
            if len(buf) > 12_000_000 or pkt[tcp+13] & 5:
                flows.pop(flow, None)


def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import qos_profile_sensor_data

    emit("observer_pid", pid=os.getpid())
    map_only = sys.argv[1] == "--map-only"
    if not map_only and int(sys.argv[1]):
        threading.Thread(target=observe_goal_port, args=(int(sys.argv[1]), json.loads(sys.argv[2])), daemon=True).start()
    rclpy.init(args=[])
    node = rclpy.create_node("office_demo34_map_observer" if map_only else "office_demo34_ground_truth_observer")
    last = {}


    def sample(msg):
        kind = "pose" if isinstance(msg,Odometry) else "map_pose"
        now = time.monotonic()
        if now - last.get(kind,0) < (0.45 if kind=="pose" else 4):
            return
        last[kind] = now
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        emit(kind, frame=msg.header.frame_id, x=p.x, y=p.y, yaw=yaw,
             sim_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec)

    node.create_subscription(PoseWithCovarianceStamped, "/robonix/map/pose", sample, qos_profile_sensor_data)
    if map_only:
        deadline = time.monotonic()+int(sys.argv[2])
        while time.monotonic() < deadline:
            rclpy.spin_once(node,timeout_sec=1)
    else:
        node.create_subscription(Odometry, "/webots/ground_truth/odom", sample, qos_profile_sensor_data)
        rclpy.spin(node)


if __name__ == "__main__":
    if sys.argv[1] == "--goal-only":
        observe_goal_port(int(sys.argv[2]), json.loads(sys.argv[3]))
    else:
        main()
