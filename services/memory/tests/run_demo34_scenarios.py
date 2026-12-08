# SPDX-License-Identifier: MulanPSL-2.0
"""Demo 3/4 service-level scenario harness (memory service, no Webots/Pilot).

Clear → seed (scripts/demo34_fixture.json) → run the 10 scenarios and record
per-scenario 步骤 / 关键点数据 / 判定 as structured JSON + readable text.

Run with the repo .venv that has pymongo/pymilvus/onnxruntime:

    /home/user/robonix/.venv/bin/python3 \
        services/memory/tests/run_demo34_scenarios.py

Writes services/memory/tests/demo34_results.json and prints a report.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MEM_SVC = REPO_ROOT / "services" / "memory"
sys.path.insert(0, str(MEM_SVC))

MONGO_URI = "mongodb://127.0.0.1:27017/robonix_memory"
MILVUS_URI = str(MEM_SVC / "memory" / "robonix_memory.db")
DATA_DIR = str(MEM_SVC / "memory")
PTDL_PATH = str(MEM_SVC / "memory" / "ptdl_store.json")
GRAPH_JSON = os.path.join(DATA_DIR, "graph_store.json")
RESULTS_PATH = MEM_SVC / "tests" / "demo34_results.json"

FIXTURE = json.loads((REPO_ROOT / "scripts" / "demo34_fixture.json").read_text(encoding="utf-8"))


def _sha1(text: str) -> str:
    return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()


def _build_backends():
    from memory_service.storage.mongo_backend import MongoBackend
    from memory_service.storage.milvus_backend import MilvusBackend
    from memory_service.storage.bge_embedder import BgeEmbedder
    from memory_service.storage.embedding_config import EmbeddingModelConfig

    mongo = MongoBackend(uri=MONGO_URI)
    milvus = MilvusBackend(uri=MILVUS_URI)
    bge = BgeEmbedder(EmbeddingModelConfig())
    return mongo, milvus, bge


def _clean(mongo, milvus):
    """Clear plan/plan_failure/scene in Mongo + Milvus, and the JSON fallbacks
    so a stale JSON file cannot backfill old data on the next load."""
    mongo.clear_plans()
    mongo.clear_failures()
    mongo.clear_scene()
    mongo.clear_edges()
    milvus.clear_kind("plan")
    milvus.clear_kind("plan_failure")
    milvus.clear_kind("scene")
    for p in (GRAPH_JSON, PTDL_PATH):
        Path(p).unlink(missing_ok=True)


def _seed(mongo, milvus, bge):
    from memory_service.storage.ptdl_store import PtdlStore
    from memory_service.storage.graph_store import GraphStore
    from memory_service.core.types import (
        MemoryNode, ObjectCoord, SpatialContext, NodeType, TagSet,
    )

    ptdl = PtdlStore(path=PTDL_PATH, mongo=mongo, milvus=milvus, embedder=bge)
    graph = GraphStore(data_dir=DATA_DIR, mongo=mongo, milvus=milvus, embedder=bge)

    for p in FIXTURE.get("plans", []):
        ptdl.add(
            query=p["query"], description=p.get("description", ""),
            steps=p.get("steps", []), plan_count=int(p.get("plan_count", 1)),
            canceled_count=int(p.get("canceled_count", 0)),
            rtdl_plan=p.get("rtdl_plan"), raw_rtdl=p.get("raw_rtdl"),
            plan_id=p.get("plan_id"),
        )
    for f in FIXTURE.get("failures", []):
        ptdl.save_failure(
            execution_id=f["execution_id"], query=f["query"],
            failure_summary=f.get("failure_summary", ""),
            session_id=f.get("session_id", ""), boot_id=f.get("boot_id", ""),
            timestamp_ns=int(f.get("timestamp_ns", 0)),
        )
    # 3 fixture objects (glass / knife / cable, all with safety_note) + one
    # extra object WITHOUT a safety note for D4-3 (缺省).
    objects = list(FIXTURE.get("objects", [])) + [{
        "object_id": "demo34.obj.mug_001", "label": "mug",
        "caption": "a ceramic mug on the desk", "safety_note": "",
        "x": 2.0, "y": 1.0, "z": 1.0, "frame_id": "map",
    }]
    for o in objects:
        coord = ObjectCoord(
            obj_id=o["object_id"], label=o.get("label", ""),
            x=float(o.get("x", 0.0)), y=float(o.get("y", 0.0)),
            z=float(o.get("z", 0.0)), safety_note=o.get("safety_note", ""),
        )
        summary = o.get("caption", "") or coord.label
        node = MemoryNode(
            node_id=0, summary=summary, summary_zh=summary, summary_en=summary,
            timestamp=int(o.get("timestamp_ns", 0)) or time.time_ns(),
            spatial_data=SpatialContext(objects=[coord], origin=o.get("frame_id", "map")),
            tags=TagSet(action_type="observe", task_type="observe",
                        objects_present=[coord.label]),
            node_type=NodeType.OBJECT_OBSERVATION, created_at=time.time_ns(), version=1,
        )
        graph.add_node(node)

    return ptdl, graph


def _search(graph, tags, vectors, milvus, ptdl, bge, query, *, domain, routes, top_k=10):
    from memory_service.core.fusion import FusedSearch
    searcher = FusedSearch(graph=graph, tags=tags, vectors=vectors,
                           milvus=milvus, ptdl=ptdl, bge=bge)
    return asyncio.run(searcher.search(query, top_k=top_k, domain=domain, routes=routes))


def _fmt_hit(r):
    kind = r.get("kind")
    payload = r.get(kind) or {}
    if kind == "plan":
        txt = f"plan query={payload.get('query')!r}"
    elif kind == "plan_failure":
        txt = f"plan_failure query={payload.get('query')!r} summary={payload.get('failure_summary')!r}"
    else:
        objs = (payload.get("spatial_data") or {}).get("objects", [])
        labels = [(o.get("label"), o.get("safety_note") or "") for o in objs]
        txt = f"{kind} summary={payload.get('summary')!r} objects={labels}"
    return (f"doc_id={r.get('doc_id')} kind={r.get('kind')} "
            f"sim={r.get('similarity')} rrf={r.get('score')} | {txt}")


def main() -> int:
    mongo, milvus, bge = _build_backends()
    print(f"backends: mongo={mongo.available} milvus={milvus.available} "
          f"bge_semantic={bge.is_semantic}")

    _clean(mongo, milvus)
    print("cleaned: plan_tasks / plan_failures / scene_nodes / edges + "
          "milvus kind=plan|plan_failure|scene + JSON fallbacks")

    ptdl, graph = _seed(mongo, milvus, bge)
    print(f"seeded: plans={mongo.count_plans()} failures={mongo.count_failures()} "
          f"scene_nodes={mongo.count_scene()} milvus_rows={milvus.count()}")

    # Faithful mem_search wiring (service.py): BM25-only VectorStore by default.
    from memory_service.storage.tag_index import TagIndex
    from memory_service.storage.vector_store import VectorStore
    tags = TagIndex()
    vectors = VectorStore(alpha=0.3, embedding_enabled=False, embedder=None)
    nodes = [graph.get_node(nid) for nid in graph.all_ids()]
    tags.rebuild([n for n in nodes if n is not None])
    vectors.rebuild([(n.node_id, n.embedding, n.summary) for n in nodes if n is not None])

    from memory_service.core.fusion import FusedSearch
    results = {}  # scenario_id -> {steps, key_data, verdict, details}

    # ── Demo 3: failure memory ──────────────────────────────────────────
    plan_routes = ["vector"]
    D3_FIX = {f["query"]: f for f in FIXTURE["failures"]}
    D3_PLAN = FIXTURE["plans"][0]

    # D3-1
    q = "去 4D 影院怎么走"
    r = _search(graph, tags, vectors, milvus, ptdl, bge, q, domain="plan", routes=plan_routes)
    hits = r["results"]
    fail_hits = [h for h in hits if h.get("kind") == "plan_failure"]
    ok = bool(fail_hits) and ("A 通道" in fail_hits[0]["plan_failure"]["failure_summary"]
                              or "围挡" in fail_hits[0]["plan_failure"]["failure_summary"])
    results["D3-1"] = {
        "steps": ["query='去 4D 影院怎么走' → FusedSearch(domain=plan, routes=[vector], top_k=10)",
                  "从返回结果中筛 kind=plan_failure，读其 failure_summary"],
        "key_data": {
            "query": q,
            "hits": [_fmt_hit(h) for h in hits],
            "failure_hit": (fail_hits[0].get("plan_failure") if fail_hits else None),
        },
        "verdict": "通" if ok else "不通",
    }

    # D3-2
    q = "4D 影院路线"
    r = _search(graph, tags, vectors, milvus, ptdl, bge, q, domain="plan", routes=plan_routes)
    hits = r["results"]
    kinds = {h.get("kind") for h in hits}
    plan_hits = [h for h in hits if h.get("kind") == "plan"]
    fail_hits = [h for h in hits if h.get("kind") == "plan_failure"]
    ok = "plan" in kinds and "plan_failure" in kinds
    results["D3-2"] = {
        "steps": ["query='4D 影院路线' → FusedSearch(domain=plan, routes=[vector], top_k=10)",
                  "确认返回集同时含 kind=plan 与 kind=plan_failure，并按 kind 区分"],
        "key_data": {
            "query": q,
            "kinds_present": sorted(kinds),
            "plan_hits": [_fmt_hit(h) for h in plan_hits],
            "failure_hits": [_fmt_hit(h) for h in fail_hits],
        },
        "verdict": "通" if ok else "不通",
    }

    # D3-3
    q = "去茶水间"
    r = _search(graph, tags, vectors, milvus, ptdl, bge, q, domain="plan", routes=plan_routes)
    hits = r["results"]
    sims = []
    for h in hits:
        kind = h.get("kind")
        payload = h.get(kind) or {}
        sims.append({"query": payload.get("query"), "kind": kind,
                     "sim": h.get("similarity")})
    tea = next((s for s in sims if s["query"] == "去茶水间拿一杯水"), None)
    fourd = next((s for s in sims if "4D" in (s["query"] or "")), None)
    tea_rank = sims.index(tea) if tea else None
    fourd_rank = sims.index(fourd) if fourd else None
    ok = tea is not None and (fourd is None or (tea_rank < fourd_rank))
    results["D3-3"] = {
        "steps": ["query='去茶水间' → FusedSearch(domain=plan, routes=[vector], top_k=10)",
                  "记录全部命中 sim，确认茶水间失败排在 4D 失败之前（负例不误命中）"],
        "key_data": {"query": q, "hits_sorted": sims,
                     "tea_rank": tea_rank, "fourd_rank": fourd_rank},
        "verdict": "通" if ok else "不通",
    }

    # D3-4
    fails = mongo.all_failures()
    key_sets = [sorted(set(d.keys()) - {"_id"}) for d in fails]
    forbidden = {"rtdl_plan", "raw_rtdl", "plans", "steps", "description",
                 "plan_count", "canceled_count"}
    leaked = [sorted(set(k) & forbidden) for k in key_sets]
    ok = all(not l for l in leaked) and all("failure_summary" in k for k in key_sets)
    results["D3-4"] = {
        "steps": ["读 Mongo plan_failures 全部 3 条记录",
                  "检查每条字段集合，确认只有 query+failure_summary+溯源，无 RTDL/plan 树字段"],
        "key_data": {
            "records": [
                {"execution_id": d.get("execution_id"), "fields": sorted(d.keys()),
                 "query": d.get("query"), "failure_summary": d.get("failure_summary"),
                 "session_id": d.get("session_id"), "boot_id": d.get("boot_id")}
                for d in fails
            ],
            "forbidden_fields_found": leaked,
        },
        "verdict": "通" if ok else "不通",
    }

    # D3-5
    searcher = FusedSearch(milvus=milvus, ptdl=ptdl, bge=bge)
    checks = []
    for q in list(D3_FIX.keys()):
        key = _sha1(q)
        resolved = searcher._resolve(key)
        checks.append({
            "query": q, "sha1(query)": key,
            "resolve_kind": resolved.get("kind") if resolved else None,
            "resolve_has_failure_summary": bool(resolved and resolved.get("payload", {}).get("failure_summary")),
        })
    plan_key = _sha1(D3_PLAN["query"])
    plan_resolved = searcher._resolve(plan_key)
    same_keyspace = (plan_key not in ("", None) and all(len(c["sha1(query)"]) == 40 for c in checks))
    ok = (all(c["resolve_kind"] == "plan_failure" and c["resolve_has_failure_summary"] for c in checks)
          and plan_resolved is not None and plan_resolved["kind"] == "plan"
          and same_keyspace)
    results["D3-5"] = {
        "steps": ["对每条失败记录算 doc_id=sha1(query)",
                  "确认其等于 Milvus 向量 doc_id，且 _resolve(sha1) 能解析回 plan_failure（不被丢弃）",
                  "确认成功 plan 的 doc_id 同键空间（同为 sha1 40 位十六进制）"],
        "key_data": {
            "failure_keys": checks,
            "success_plan": {"query": D3_PLAN["query"], "sha1(query)": plan_key,
                             "resolve_kind": plan_resolved.get("kind") if plan_resolved else None},
            "same_sha1_keyspace": same_keyspace,
        },
        "verdict": "通" if ok else "不通",
    }

    # ── Demo 4: object safety notes ─────────────────────────────────────
    scene_routes = ["vector", "keyword", "tag", "causal"]

    def find_object_node(obj_id):
        for nid in graph.all_ids():
            n = graph.get_node(nid)
            if n and n.spatial_data:
                for o in n.spatial_data.objects:
                    if o.obj_id == obj_id:
                        return n
        return None

    def scene_safety_notes(obj_id):
        n = find_object_node(obj_id)
        if n is None or not n.spatial_data:
            return None
        return [(o.obj_id, o.safety_note) for o in n.spatial_data.objects if o.obj_id == obj_id]

    # D4-1
    knife = "demo34.obj.knife_001"
    note = "blade is sharp — hold by the grip, keep the edge away from the body"
    # Set a *distinct* note so the set path actually changes something (the
    # seed already wrote `note`, so setting the identical string is a no-op).
    note_set = "blade is extremely sharp — handle only by the grip, wear gloves"
    updated = graph.set_object_safety_note(knife, note_set)
    r = _search(graph, tags, vectors, milvus, ptdl, bge, "knife",
                domain="scene", routes=scene_routes, top_k=5)
    knife_hits = [h for h in r["results"]
                  if any(o.get("obj_id") == knife
                         for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", []))]
    notes_returned = [o.get("safety_note")
                      for h in knife_hits
                      for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", [])
                      if o.get("obj_id") == knife]
    ok = updated >= 1 and any(n == note_set for n in notes_returned)
    results["D4-1"] = {
        "steps": [f"set_object_safety_note({knife!r}, note) → 返回 updated_nodes",
                  "mem_search('knife', domain=scene) → 读返回 payload 的 spatial_data.objects[].safety_note"],
        "key_data": {"updated_nodes": updated, "notes_in_hits": notes_returned,
                     "note_set": note_set},
        "verdict": "通" if ok else "不通",
    }

    # D4-2
    updated = graph.set_object_safety_note(knife, "")
    after = scene_safety_notes(knife)
    r = _search(graph, tags, vectors, milvus, ptdl, bge, "knife",
                domain="scene", routes=scene_routes, top_k=5)
    knife_hits = [h for h in r["results"]
                  if any(o.get("obj_id") == knife
                         for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", []))]
    notes_returned = [o.get("safety_note")
                      for h in knife_hits
                      for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", [])
                      if o.get("obj_id") == knife]
    ok = updated >= 1 and all((n or "") == "" for n in notes_returned)
    results["D4-2"] = {
        "steps": [f"set_object_safety_note({knife!r}, '') 清空",
                  "mem_search('knife') → 确认返回 safety_note 为空"],
        "key_data": {"updated_nodes": updated, "notes_in_hits": notes_returned,
                     "node_note_after_clear": after},
        "verdict": "通" if ok else "不通",
    }

    # D4-3 (mug seeded with no safety_note)
    mug = "demo34.obj.mug_001"
    after = scene_safety_notes(mug)
    r = _search(graph, tags, vectors, milvus, ptdl, bge, "mug",
                domain="scene", routes=scene_routes, top_k=5)
    mug_hits = [h for h in r["results"]
                if any(o.get("obj_id") == mug
                       for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", []))]
    notes_returned = [o.get("safety_note")
                      for h in mug_hits
                      for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", [])
                      if o.get("obj_id") == mug]
    ok = after is not None and all((n or "") == "" for n in notes_returned)
    results["D4-3"] = {
        "steps": ["seed 阶段写入未带 safety_note 的物体 mug",
                  "mem_search('mug') → 确认 safety_note 为空/省略"],
        "key_data": {"node_note": after, "notes_in_hits": notes_returned},
        "verdict": "通" if ok else "不通",
    }

    # D4-4 (pure types check — no DB)
    from memory_service.core.types import ObjectCoord
    old = {"obj_id": "scene.obj.old_1", "label": "old_cup", "x": 1.0, "y": 2.0, "z": 0.5}
    coord = ObjectCoord.from_dict(old)
    ok = coord.safety_note == "" and coord.obj_id == "scene.obj.old_1"
    results["D4-4"] = {
        "steps": ["构造无 safety_note 字段的旧 ObjectCoord dict",
                  "ObjectCoord.from_dict() 反序列化，读 safety_note"],
        "key_data": {"input_dict": old, "safety_note_after_from_dict": coord.safety_note},
        "verdict": "通" if ok else "不通",
    }

    # D4-5 (vector route retrieves by safety keyword; note already folded)
    # knife note was cleared in D4-2 — restore it, plus check 'fragile' (glass,
    # only-in-note keyword) as a clean proof that the note joins the embedding.
    graph.set_object_safety_note(knife, note)
    checks = []
    for kw, expect_obj in (("fragile", "demo34.obj.glass_001"),
                           ("sharp", knife),
                           ("trip hazard", "demo34.obj.cable_001")):
        r = _search(graph, tags, vectors, milvus, ptdl, bge, kw,
                    domain="scene", routes=["vector"], top_k=10)
        hits = r["results"]
        objs_found = [
            (o.get("obj_id"), o.get("label"), o.get("safety_note") or "")
            for h in hits
            for o in (h.get("scene") or {}).get("spatial_data", {}).get("objects", [])
        ]
        top_hit = hits[0] if hits else None
        top_objs = [
            (o.get("obj_id"), o.get("label"))
            for o in ((top_hit.get("scene") or {}).get("spatial_data", {}).get("objects", []))
        ] if top_hit else []
        checks.append({
            "keyword": kw, "expect_obj": expect_obj,
            "top_hit_objects": top_objs,
            "top_sim": top_hit.get("similarity") if top_hit else None,
            "found": [o for o in objs_found if o[0] == expect_obj],
        })
    ok = all(c["found"] for c in checks)
    results["D4-5"] = {
        "steps": ["对 glass/knife/cable 各自的安全描述分别取仅出现在 safety_note 的关键词",
                  "向量路 (routes=[vector], domain=scene) 检索该关键词",
                  "确认对应物体被检到（safety_note 折入嵌入文本生效）"],
        "key_data": {"checks": checks,
                     "note": "sharp 同时出现在 knife caption 与 note；fragile/trip hazard 仅出现在 note，为干净证据"},
        "verdict": "通" if ok else "不通",
    }

    # restore knife note to seed value (leave DB in the seeded state)
    graph.set_object_safety_note(knife, note)

    summary = {k: v["verdict"] for k, v in results.items()}
    out = {"results": results, "verdicts": summary,
           "counts": {"plans": mongo.count_plans(), "failures": mongo.count_failures(),
                      "scene_nodes": mongo.count_scene(), "milvus_rows": milvus.count()}}
    RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    for k, v in results.items():
        print(f"\n### {k} — {v['verdict']}")
        for s in v["steps"]:
            print(f"  步骤: {s}")
        print(f"  关键点: {json.dumps(v['key_data'], ensure_ascii=False)}")
    print("\nverdicts:", json.dumps(summary, ensure_ascii=False))
    print("wrote", RESULTS_PATH)
    return 0 if all(v == "通" for v in summary.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
