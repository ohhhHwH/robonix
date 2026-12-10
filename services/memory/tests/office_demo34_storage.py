# SPDX-License-Identifier: MulanPSL-2.0
"""Record changes to verification fields and observed object IDs in a disposable test DB."""
import json
import sys
import time
from pathlib import Path

from pymongo import MongoClient


def watch(batch):
    db = MongoClient("mongodb://" + (batch/"private/mongo.address").read_text().strip(),
                     serverSelectionTimeoutMS=1500).robonix_memory
    out = batch/"evidence/storage.jsonl"
    states, seen = {}, {}
    with out.open("x", buffering=1) as stream:
        def emit(kind, **fields):
            print(json.dumps(dict(time=time.time(), kind=kind, **fields), ensure_ascii=False), file=stream)
        emit("observer_started")
        while not (batch/"evidence/finished.json").exists():
            for p in db.plan_tasks.find({"execution_id":{"$exists":True}}, {"execution_id":1,"session_id":1,"verification_pending":1,"goal_status":1,"image_ref":1,"frame_ts":1,"image_sha256":1,"capture_error":1,"final_text":1}):
                p.pop("_id")
                p["sealed"] = "final_text" in p
                p.pop("final_text", None)
                key = p["execution_id"]
                if states.get(key) != p:
                    states[key] = p
                    emit("plan", **p)
            for n in db.scene_nodes.find({"spatial_data.objects.0":{"$exists":True}}, {"timestamp":1,"spatial_data":1}):
                sp = n["spatial_data"]
                for obj in sp["objects"]:
                    key = (n["_id"], obj.get("obj_id"))
                    if key not in seen or seen[key] != obj.get("safety_note"):
                        seen[key] = obj.get("safety_note")
                        emit("object", node=n["_id"], timestamp_ns=n.get("timestamp"), origin=sp.get("origin"), object=obj)
            time.sleep(1)
    db.client.close()


if __name__ == "__main__":
    watch(Path(sys.argv[1]).resolve())
