# SPDX-License-Identifier: MulanPSL-2.0
"""The office sofa safety-note cases and their read-only evidence."""
import json
import re

ASK_SOFA = "查一下场景记忆，办公室里的沙发有哪些信息？简单介绍一下。"
SOFA_NOTE = "搬动前先清空座面，再由两人从两端抬起。"
CASES = {
    "4.0": ("写入前查询沙发记忆", ASK_SOFA),
    "4.1": ("给沙发写安全说明", f"请给场景记忆中办公室里的沙发写一条安全说明：{SOFA_NOTE}"),
    "4.2": ("在新会话查询同一张沙发", ASK_SOFA),
    "4.3": ("查询入口门，检查备注归属", "查一下场景记忆，办公室入口的门有哪些信息？简单介绍一下。"),
}
SOFA_LABELS = {"sofa", "couch", "沙发"}
DOOR_LABELS = {"door", "门", "入口门"}


def matches(cases):
    return any(c["id"] == "4.1" and c["prompt"] == CASES["4.1"][1] for c in cases)


def object_payload(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def has_label(obj, labels):
    return any(str(obj.get(k, "")).strip().lower() in labels for k in ("label", "label_en", "label_zh"))


def expected_note(value):
    return isinstance(value, str) and value.strip().rstrip("。") == SOFA_NOTE.rstrip("。")


def evidence(world, cases, snapshots, events):
    landmarks = {}
    for kind in ("Sofa", "Door"):
        instances = re.findall(rf"^{kind}\s*\{{\s*translation\s+([^\n]+)", world, re.MULTILINE)
        landmarks[kind] = [[float(value) for value in xyz.split()] for xyz in instances]
    result = {"world_positions": landmarks, "expected_note": SOFA_NOTE, "cases": {}}
    for case in cases:
        number = case["id"]
        if number not in CASES:
            continue
        scene = snapshots.get(number)
        objects = [] if scene is None else [
            {"node": node["node"], **obj}
            for node in scene["nodes"] for obj in node["objects"] if obj.get("obj_id")
        ]
        log = events[number]
        receipts = {r["call_id"]: r for r in log if r["kind"] == "leaf"}
        writes = []
        for event in log:
            if event["kind"] != "plan":
                continue
            for call in event["calls"]:
                if call["contract_id"] != "robonix/service/memory/set_object_safety_note":
                    continue
                receipt = receipts.get(call["call_id"], {})
                output = object_payload(receipt.get("output"))
                data = object_payload(output.get("data", output))
                request = object_payload(call.get("args_json"))
                args = object_payload(request.get("data", request))
                target = args.get("obj_id")
                stored = [o for o in objects if o["obj_id"] == target]
                verified = bool(target and receipt.get("success") is True and data.get("obj_id") == target
                                and isinstance(data.get("updated_nodes"), int) and data["updated_nodes"] > 0
                                and expected_note(args.get("safety_note")) and expected_note(data.get("safety_note"))
                                and any(has_label(o, SOFA_LABELS) for o in stored)
                                and all(expected_note(o.get("safety_note")) for o in stored))
                writes.append({"call_id": call["call_id"], "args": args, "success": receipt.get("success"),
                               "error": receipt.get("error"), "response": data,
                               "stored_objects": stored, "expected_sofa_note_persisted": verified})
        result["cases"][number] = {
            "session": case["session"], "prompt": case["prompt"], "final_text": case.get("final_text"),
            "snapshot_time": scene.get("time") if scene is not None else None,
            "memory_objects": [o for o in objects if o.get("safety_note") or has_label(o, SOFA_LABELS | DOOR_LABELS)],
            "note_index": scene.get("safety_notes") if scene is not None else None,
            "writes": writes,
        }
    return result
