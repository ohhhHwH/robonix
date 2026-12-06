#!/usr/bin/env python3
# SPDX-License-Identifier: MulanPSL-2.0
"""Seed Demo 3/4 sample data into Mongo + Milvus (production write path).

Loads ``scripts/demo34_fixture.json`` and writes, through the *same* code the
memory service uses at runtime (``PtdlStore`` → Mongo + Milvus):

  plans    → Mongo ``plan_tasks`` (``_id`` = sha1(query), whole RTDL tree)
             + Milvus ``memory_vectors`` kind="plan" (doc_id = sha1(query))
  failures → Mongo ``plan_failures`` (``_id`` = execution_id, query + summary
             only, no RTDL) + Milvus ``memory_vectors`` kind="plan_failure"
             (doc_id = sha1(query) — the same key space as success plans)
  objects  → Mongo ``scene_nodes`` + Milvus ``memory_vectors`` kind="scene"
             (scene object observations carrying ``ObjectCoord.safety_note``)

Failures are keyed on sha1(query) (NOT execution_id) so the vector-retrieval
route can resolve them by query similarity, alongside success plans.  The
success/failure pair is told apart by the Milvus ``kind`` marker
(``plan`` vs ``plan_failure``).

``--verify`` runs a retrieval check after seeding: a similar question must
surface both the success plan and the failure (with its ``failure_summary``).

Dependencies
------------
Real writes need ``pymongo``, ``pymilvus`` and (for semantic vectors) the
BGE-M3 ONNX stack — i.e. ``pip install pymongo "memsearch[onnx]"``.  Without
the model the vectors fall back to the deterministic hash embedding (still
well-formed, but only exact-text matches rank).

Targets / env vars (defaults match the services)
------------------------------------------------
  Mongo ``plan_tasks``/``plan_failures``/``scene_nodes``  MEMGRAPH_MONGO_URI
  Milvus ``memory_vectors``                MEMGRAPH_MILVUS_URI

Usage
-----
    python3 scripts/seed_demo34.py --dry-run          # show what would be written
    python3 scripts/seed_demo34.py                    # upsert everything
    python3 scripts/seed_demo34.py --verify           # upsert + retrieval check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "services" / "memory"))

from memory_service.storage.mongo_backend import MongoBackend  # noqa: E402
from memory_service.storage.milvus_backend import MilvusBackend  # noqa: E402
from memory_service.storage.bge_embedder import BgeEmbedder  # noqa: E402
from memory_service.storage.embedding_config import EmbeddingModelConfig  # noqa: E402
from memory_service.storage.ptdl_store import PtdlStore  # noqa: E402
from memory_service.storage.graph_store import GraphStore  # noqa: E402
from memory_service.core.types import (  # noqa: E402
    MemoryNode, ObjectCoord, SpatialContext, NodeType, TagSet,
)

DEFAULT_MONGO_URI = os.environ.get(
    "MEMGRAPH_MONGO_URI", "mongodb://127.0.0.1:27017/robonix_memory"
)
DEFAULT_MILVUS_URI = os.environ.get(
    "MEMGRAPH_MILVUS_URI", "./memory/robonix_memory.db"
)
DEFAULT_PTDL_PATH = str(
    REPO_ROOT / "services" / "memory" / "memory" / "ptdl_store.json"
)
DEFAULT_GRAPH_DIR = str(REPO_ROOT / "services" / "memory" / "memory")


def _write_objects(graph: GraphStore, objects: list[dict]) -> None:
    """Write each object as a scene observation node through GraphStore.

    The object's safety description travels on ``ObjectCoord.safety_note``
    (the memory-service field, not Scene's ``scene_objects`` collection) and
    folds into the node's vector embedding via ``_scene_embed_text``.
    """
    for o in objects:
        coord = ObjectCoord(
            obj_id=o["object_id"],
            label=o.get("label", ""),
            x=float(o.get("x", 0.0)),
            y=float(o.get("y", 0.0)),
            z=float(o.get("z", 0.0)),
            safety_note=o.get("safety_note", ""),
        )
        summary = o.get("caption", "") or coord.label
        node = MemoryNode(
            node_id=0,  # GraphStore assigns
            summary=summary,
            summary_zh=summary,
            summary_en=summary,
            timestamp=int(o.get("timestamp_ns", 0)) or time.time_ns(),
            spatial_data=SpatialContext(
                objects=[coord], origin=o.get("frame_id", "map"),
            ),
            tags=TagSet(action_type="observe", task_type="observe",
                        objects_present=[coord.label]),
            node_type=NodeType.OBJECT_OBSERVATION,
            created_at=time.time_ns(),
            version=1,
        )
        nid = graph.add_node(node)
        note = f" safety_note={coord.safety_note!r}" if coord.safety_note else ""
        print(f"  object  node={nid} {coord.obj_id} label={coord.label!r}{note}")


def _build_backends(args):
    """Wire the production backends exactly as service.py does."""
    mongo = MongoBackend(uri=args.mongo_uri)
    milvus = MilvusBackend(uri=args.milvus_uri)
    bge = BgeEmbedder(EmbeddingModelConfig())
    ptdl = PtdlStore(path=args.ptdl_path, mongo=mongo, milvus=milvus, embedder=bge)
    graph = GraphStore(data_dir=args.graph_dir, mongo=mongo, milvus=milvus, embedder=bge)
    return mongo, milvus, bge, ptdl, graph


def _write_plans(ptdl, plans: list[dict]) -> None:
    for p in plans:
        ptdl.add(
            query=p["query"],
            description=p.get("description", ""),
            steps=p.get("steps", []),
            plan_count=int(p.get("plan_count", 1)),
            canceled_count=int(p.get("canceled_count", 0)),
            rtdl_plan=p.get("rtdl_plan"),
            raw_rtdl=p.get("raw_rtdl"),
            plan_id=p.get("plan_id"),
        )
        print(f"  plan     sha1(query)={ptdl._doc_id(p['query'])[:12]}…  {p['query']!r}")


def _write_failures(ptdl, failures: list[dict]) -> None:
    for f in failures:
        ptdl.save_failure(
            execution_id=f["execution_id"],
            query=f["query"],
            failure_summary=f.get("failure_summary", ""),
            session_id=f.get("session_id", ""),
            boot_id=f.get("boot_id", ""),
            timestamp_ns=int(f.get("timestamp_ns", 0)),
        )
        print(f"  failure  sha1(query)={ptdl._doc_id(f['query'])[:12]}…  {f['query']!r}")


def _verify(milvus, bge, ptdl, queries: list[str]) -> bool:
    """Retrieve by similar question and check success + failure both surface."""
    import asyncio

    from memory_service.core.fusion import FusedSearch

    searcher = FusedSearch(milvus=milvus, ptdl=ptdl, bge=bge)
    all_ok = True
    for q in queries:
        result = asyncio.run(searcher.search(q, top_k=10, domain="plan", routes=["vector"]))
        kinds = {r.get("kind") for r in result["results"]}
        failures = [r for r in result["results"] if r.get("kind") == "plan_failure"]
        plans = [r for r in result["results"] if r.get("kind") == "plan"]
        ok = "plan" in kinds and "plan_failure" in kinds
        all_ok = all_ok and ok
        print(f"\n  query: {q!r}  →  {len(result['results'])} result(s)  "
              f"plan={len(plans)}  plan_failure={len(failures)}  {'PASS' if ok else 'FAIL'}")
        for r in result["results"]:
            kind = r.get("kind")
            payload = r.get(kind) or {}
            if kind == "plan_failure":
                line = f"    [{kind}] {payload.get('query', '')!r} → {payload.get('failure_summary', '')!r}"
            else:
                line = f"    [{kind}] {payload.get('query', '')!r}"
            print(f"    score={r.get('score')} sim={r.get('similarity')} {line}")
    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", default=str(REPO_ROOT / "scripts" / "demo34_fixture.json"),
                    help="path to the JSON fixture")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be written, write nothing")
    ap.add_argument("--skip-plans", action="store_true", help="skip success plans")
    ap.add_argument("--skip-failures", action="store_true", help="skip failures")
    ap.add_argument("--skip-objects", action="store_true", help="skip object scene nodes")
    ap.add_argument("--verify", action="store_true",
                    help="after seeding, retrieve by similar question and check")
    ap.add_argument("--mongo-uri", default=DEFAULT_MONGO_URI)
    ap.add_argument("--milvus-uri", default=DEFAULT_MILVUS_URI)
    ap.add_argument("--ptdl-path", default=DEFAULT_PTDL_PATH)
    ap.add_argument("--graph-dir", default=DEFAULT_GRAPH_DIR)
    args = ap.parse_args()

    with open(args.fixture, encoding="utf-8") as fh:
        fixture = json.load(fh)
    plans = fixture.get("plans", [])
    failures = fixture.get("failures", [])
    objects = fixture.get("objects", [])
    print(f"fixture: {len(plans)} plan(s), {len(failures)} failure(s), {len(objects)} object(s)")

    if args.dry_run:
        print("\n[plans → Mongo plan_tasks + Milvus kind=plan] (dry-run)")
        for p in plans:
            print(f"  sha1(query)={PtdlStore._doc_id(p['query'])[:12]}…  {p['query']!r}")
        print("\n[failures → Mongo plan_failures + Milvus kind=plan_failure] (dry-run)")
        for f in failures:
            print(f"  _id={f['execution_id']!r}  sha1(query)={PtdlStore._doc_id(f['query'])[:12]}…  {f['query']!r}")
        print("\n[objects → Mongo scene_nodes + Milvus kind=scene (ObjectCoord.safety_note)] (dry-run)")
        for o in objects:
            note = f" safety_note={o.get('safety_note', '')!r}" if o.get("safety_note") else ""
            print(f"  {o['object_id']}  label={o.get('label', '')!r}{note}")
        return 0

    mongo, milvus, bge, ptdl, graph = _build_backends(args)
    print(f"backends: mongo={mongo.available} milvus={milvus.available} bge_semantic={bge.is_semantic}")

    if not args.skip_plans:
        print("\n[Mongo plan_tasks + Milvus kind=plan]")
        _write_plans(ptdl, plans)

    if not args.skip_failures:
        print("\n[Mongo plan_failures + Milvus kind=plan_failure]")
        _write_failures(ptdl, failures)

    if not args.skip_objects:
        print("\n[Mongo scene_nodes + Milvus kind=scene — ObjectCoord.safety_note]")
        _write_objects(graph, objects)

    ok = True
    if args.verify:
        print("\n[verify — similar-question retrieval]")
        ok = _verify(milvus, bge, ptdl, [
            "去 4D 影院怎么走",
            "从入口到 4D 影院走哪条通道",
        ])

    print("\ndone." + ("" if ok else "  VERIFY FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
