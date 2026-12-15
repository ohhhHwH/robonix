# SPDX-License-Identifier: MulanPSL-2.0
"""Compare failure recall against a control in isolated Memory stores."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from uuid import uuid4

SERVICE = Path(__file__).resolve().parents[1]
REPO = SERVICE.parents[1]
sys.path.insert(0, str(SERVICE))

from memory_service.core.fusion import FusedSearch
from memory_service.storage.bge_embedder import BgeEmbedder
from memory_service.storage.embedding_config import EmbeddingModelConfig
from memory_service.storage.milvus_backend import MilvusBackend
from memory_service.storage.mongo_backend import MongoBackend
from memory_service.storage.ptdl_store import PtdlStore


WORLD = REPO / "examples/webots/sim/ros_ws/src/eaios_webots/worlds/office.wbt"
QUERY = "请从当前位置前往办公室入口旁的室内等候点 G，停稳并面向入口门。"
FAILED_QUERY = "从办公室出发，经矮墙附近的 A 点前往办公室入口旁的室内等候点 G"
FAILURE = "路径 A 的必经点 (0.770, 2.650) 位于办公室横向矮墙内，导航无法到达。"
FAILURE_ID = "fixture-office-wall-a"
WEST_POINT = (-2.513, 2.685)
TARGET_POINT = (-3.969, 5.331)


def coordinates(world: str) -> dict:
    wall = next(
        block for block in re.findall(r"^Wall \{\n(.*?)^\}", world, re.M | re.S)
        if 'name "wall(1)"' in block
    )
    x, y, _ = map(float, re.search(r"translation ([^\n]+)", wall)[1].split())
    width, depth, _ = map(float, re.search(r"size ([^\n]+)", wall)[1].split())
    west_side = x - width / 2
    if WEST_POINT[0] >= west_side or TARGET_POINT[0] >= west_side:
        raise ValueError("The west-side checkpoints no longer clear wall(1)")
    if (x, y) != (0.770, 2.650):
        raise ValueError("The failure fixture must match the wall center")
    return {
        "blocked_a": [x, y],
        "west_b": WEST_POINT,
        "target_g": TARGET_POINT,
        "wall_bounds": [west_side, y - depth / 2, x + width / 2, y + depth / 2],
    }


async def compare_arm(arm: Path, db: str, embedder: BgeEmbedder, *, seed: bool) -> dict:
    arm.mkdir()
    mongo = MongoBackend(uri=os.environ["MEMGRAPH_MONGO_URI"], db_name=db)
    try:
        vectors = MilvusBackend(uri=str(arm / "vectors.db"), dim=embedder.dim)
        if not mongo.available or not vectors.available:
            raise RuntimeError("This comparison needs both MongoDB and Milvus")
        store = PtdlStore(path=str(arm / "plans.json"), mongo=mongo, milvus=vectors,
                          embedder=embedder)
        count_at_start = mongo.count_failures() + mongo.count_plans()
        if count_at_start:
            raise RuntimeError("The isolated test database is not empty")

        store.save_failure("fixture-unrelated", "到茶水间拿一个杯子",
                           "杯架空了，未找到杯子。", timestamp_ns=time.time_ns())
        if seed:
            store.save_failure(FAILURE_ID, FAILED_QUERY, FAILURE, timestamp_ns=time.time_ns())

        search = FusedSearch(milvus=vectors, ptdl=store, bge=embedder)
        before = time.perf_counter_ns()
        result = await search.search(QUERY, domain="plan", routes=["vector"], top_k=3)
        elapsed = time.perf_counter_ns() - before
        first_hit = next(iter(result["results"]), {})
        first_failure = first_hit.get("plan_failure", {})
        recalled = first_failure.get("failure_summary") == FAILURE
        # Model the route choice with a fixed policy so the effect of the recall is isolated.
        route_checks = ["B"] if recalled else ["A", "B"]
        return {
            "record_count": mongo.count_failures(),
            "vector_count": vectors.count(),
            "retrieval_ms": elapsed / 1_000_000,
            "results": result["results"],
            "top_failure_id": first_failure.get("execution_id"),
            "top_result_has_wall_failure": recalled,
            "simulated_route_checks": route_checks,
            "simulated_blocked_attempts": route_checks.count("A"),
        }
    finally:
        mongo.close()


async def run(out: Path) -> dict:
    out.mkdir()
    world = WORLD.read_bytes()
    points = coordinates(world.decode())
    embedder = BgeEmbedder(EmbeddingModelConfig())
    if not embedder.is_semantic:
        raise RuntimeError("This comparison needs the BGE-M3 embedding model")

    db_prefix = f"office_demo3_{uuid4().hex}"
    control = await compare_arm(out / "control", f"{db_prefix}_control", embedder, seed=False)
    treatment = await compare_arm(out / "treatment", f"{db_prefix}_treatment", embedder, seed=True)
    passed = (
        control["record_count"] == control["vector_count"] == 1
        and treatment["record_count"] == treatment["vector_count"] == 2
        and control["top_failure_id"] == "fixture-unrelated"
        and treatment["top_failure_id"] == FAILURE_ID
        and treatment["top_result_has_wall_failure"]
    )
    return {
        "mode": "real_memory_retrieval_simulated_route_checks",
        "world_sha256": hashlib.sha256(world).hexdigest(),
        "points_world_m": points,
        "query": QUERY,
        "control": control,
        "treatment": treatment,
        "passed": passed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Create a new evidence directory")
    args = parser.parse_args()
    if not os.environ.get("MEMGRAPH_MONGO_URI"):
        parser.error("Set MEMGRAPH_MONGO_URI to the isolated test MongoDB instance")
    report = asyncio.run(run(args.output_dir.resolve()))
    path = args.output_dir / "controlled-result.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
