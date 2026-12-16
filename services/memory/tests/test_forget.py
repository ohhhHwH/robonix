# SPDX-License-Identifier: MulanPSL-2.0
"""Capacity and recovery checks with isolated graph stores."""

import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory_service.core.forget import DAY, ForgetPolicy, retention_score, select_deletions
from memory_service.core.remember import RememberPipeline
from memory_service.core.types import (
    LogRecord, MemoryNode, NodeType, ObjectCoord, RememberRequest, SpatialContext,
    TagFilter, TagSet,
)
from memory_service.storage.graph_store import GraphStore
from memory_service.storage.image_store import ImageStore
from memory_service.storage.tag_index import TagIndex
from memory_service.storage.vector_store import VectorStore


def old(age=180, **fields):
    return MemoryNode(created_at=time.time_ns() - age * DAY, **fields)


def start(graph, policy, images=None):
    nodes = graph.get_nodes(graph.all_ids())
    tags = TagIndex()
    vectors = VectorStore(embedding_enabled=False)
    tags.rebuild(nodes)
    vectors.rebuild([(n.node_id, n.embedding, n.summary) for n in nodes])
    graph.start_forgetting(policy, tags=tags, vectors=vectors, images=images)
    return tags, vectors


def wait(graph):
    worker = graph._worker
    if worker:
        worker.join(15)
        assert not worker.is_alive()


def test_score_and_strict_threshold():
    now = 500 * DAY
    node = MemoryNode(created_at=now - 90 * DAY, last_access=now - 60 * DAY,
                      access_count=32, tags=TagSet(quality_score=.8))
    parts = retention_score(node, now)
    assert parts["score"] == pytest.approx(.15 * .5 + .3 * .25 + .3 + .15 * .8 + .10)
    assert retention_score(node, now, duplicate=True)["score"] == pytest.approx(parts["score"] - .09)
    assert select_deletions([node], set(), ForgetPolicy(1, 0, parts["score"]), now) == []
    node.access_count = 1000
    assert retention_score(node, now)["frequency"] == 1
    node.last_access = node.access_count = 0
    assert retention_score(node, now)["recency"] == 0
    assert retention_score(node, now)["frequency"] == 0
    assert select_deletions([node], set(), ForgetPolicy(1, 0, 0), now) == []


def test_config(tmp_path, monkeypatch):
    for name in ("MEMGRAPH_CAPACITY", "MEMGRAPH_FORGET_TARGET", "MEMGRAPH_FORGET_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)
    assert ForgetPolicy.load(tmp_path) == ForgetPolicy()
    config = tmp_path / "forget_policy.json"
    config.write_text('{"capacity":10,"target":5,"threshold":0.25}')
    assert ForgetPolicy.load(tmp_path) == ForgetPolicy(10, 5, .25)
    config.unlink()
    monkeypatch.setenv("MEMGRAPH_CAPACITY", "8")
    monkeypatch.delenv("MEMGRAPH_FORGET_TARGET", raising=False)
    monkeypatch.setenv("MEMGRAPH_FORGET_THRESHOLD", "0.23")
    assert ForgetPolicy.load(tmp_path) == ForgetPolicy(8, 8, .23)
    for args in [(0, 0, .4), (3, 4, .4), (2, -1, .4), (2, 2, float("nan")), (1, 1, 1.1)]:
        with pytest.raises(ValueError):
            ForgetPolicy(*args)


def test_trigger_only_after_overflow_and_stop_at_target(tmp_path):
    graph = GraphStore(str(tmp_path))
    start(graph, ForgetPolicy(3, 2, .4))
    first = graph.add_node(old(60))
    second = graph.add_node(old(150))
    assert graph.count() == 2 and graph._worker is None
    third = graph.add_node(old(120))
    assert graph.count() == 3 and not (tmp_path / "forget.json").exists()
    fourth = graph.add_node(MemoryNode())
    wait(graph)
    assert graph.all_ids() == [first, fourth]
    journal = json.loads((tmp_path / "forget.json").read_text())
    assert not journal["pending"]
    assert [v["node_id"] for v in journal["deleted"]] == [second, third]
    assert GraphStore(str(tmp_path)).all_ids() == [first, fourth]


def test_cleanup_crosses_capacity_in_batches(tmp_path, monkeypatch):
    monkeypatch.setattr("memory_service.core.forget.BATCH_SIZE", 2)
    graph = GraphStore(str(tmp_path))
    for age in range(120, 126):
        graph.add_node(old(age))
    start(graph, ForgetPolicy(5, 1))
    wait(graph)
    assert graph.all_ids() == [0]
    assert not graph.pending_deletions()


def test_legacy_bad_timestamp_does_not_block_other_candidates(tmp_path):
    graph = GraphStore(str(tmp_path))
    malformed = graph.add_node(old(timestamp="not a date"))
    graph.add_node(old())
    start(graph, ForgetPolicy(1, 1))
    wait(graph)
    assert graph.all_ids() == [malformed]


def test_simultaneous_writes_use_one_cleanup_worker(tmp_path, monkeypatch):
    graph = GraphStore(str(tmp_path))
    for i in range(4):
        graph.add_node(old(100 + i))
    start(graph, ForgetPolicy(4, 4))
    scoring, resume = threading.Event(), threading.Event()

    def pause(*args):
        scoring.set()
        assert resume.wait(5)
        return select_deletions(*args)

    monkeypatch.setattr("memory_service.storage.graph_store.select_deletions", pause)
    graph.add_node(MemoryNode())
    assert scoring.wait(5)
    worker = graph._worker
    writer = threading.Thread(target=graph.add_node, args=(MemoryNode(),))
    writer.start()
    writer.join(2)
    resume.set()
    assert not writer.is_alive() and graph._worker in (worker, None)
    wait(graph)
    assert graph.all_ids() == [0, 1, 4, 5]


def test_access_during_mongo_outage_survives_recovery(tmp_path):
    graph = GraphStore(str(tmp_path))
    nid = graph.add_node(old())
    stale = MemoryNode.from_dict(graph.get_node(nid).to_dict())
    graph.record_access([nid])
    graph.add_node(old())

    class Mongo:
        available = True

        def all_nodes(self):
            return [stale]

        def all_edges(self):
            return []

    restored = GraphStore(str(tmp_path), mongo=Mongo()).get_node(nid)
    assert restored.access_count == 1 and restored.last_access > 0


def test_protected_and_above_threshold_can_exceed_capacity(tmp_path):
    graph = GraphStore(str(tmp_path))
    ids = [graph.add_node(old(node_type=t)) for t in (NodeType.FIXED, NodeType.LESSON, NodeType.SKILL)]
    obj = ObjectCoord("plant", "plant", safety_note="Keep upright")
    ids.append(graph.add_node(old(spatial_data=SpatialContext([obj], "map"))))
    ids.append(graph.add_node(old(last_access=time.time_ns() - DAY, access_count=1)))
    ids.append(graph.add_node(old(age=2)))
    ids.append(graph.add_node(old(access_count=32, last_access=time.time_ns() - 60 * DAY)))
    ids.append(graph.add_node(old(raw_log=LogRecord(tag="safety_constraint"))))
    parent = graph.add_node(old())
    ids.append(parent)
    graph.add_edge(parent, ids[0])
    graph.add_node(old())
    start(graph, ForgetPolicy(3, 2, .4))
    wait(graph)
    assert graph.all_ids() == ids
    assert graph.get_children(parent) == [ids[0]]


def test_duplicate_requires_matching_content_and_keeps_representative():
    now = 500 * DAY
    nodes = [MemoryNode(node_id=i, summary="Globe", raw_log=LogRecord(tag="scene", msg=msg),
                        created_at=now - 90 * DAY)
             for i, msg in enumerate(("Exhibit A", "Exhibit A", "Exhibit B"))]
    chosen = select_deletions(nodes, set(), ForgetPolicy(2, 1, .20), now)
    assert [row["node_id"] for row in chosen] == [0]
    assert chosen[0]["uniqueness"] == .1
    nodes[0].image_refs = ["data/images/0/frame_0001.jpg"]
    assert not select_deletions(nodes, set(), ForgetPolicy(2, 1, .20), now)
    assert [r["node_id"] for r in select_deletions(nodes[::-1], set(), ForgetPolicy(2, 1), now)] == [0, 1]


def test_image_ownership_edges_and_indexes(tmp_path):
    images = ImageStore(str(tmp_path / "data/images"))
    graph = GraphStore(str(tmp_path))
    owner = graph.add_node(old(summary="retained"))
    shared = images.save(owner, b"shared")
    retired = graph.add_node(old(summary="museum", tags=TagSet(objects_present=["museum"]),
                                 raw_log=LogRecord(tag="scene"),
                                 spatial_data=SpatialContext([ObjectCoord("a", "museum")], "map")))
    local = images.save(retired, b"old")
    archived = images.save("exec-" + "a" * 40, b"archive")
    live = graph.add_node(MemoryNode(image_refs=[shared]))
    graph.add_edge(retired, live, inferred=True)
    assert graph.list_mem_objects()["total"] == 1
    tags, vectors = start(graph, ForgetPolicy(2, 1), images)
    wait(graph)
    assert graph.all_ids() == [owner, live]
    assert graph.get_parents(live) == [] and graph.get_node(live).causal_chain == []
    assert graph.list_mem_objects()["total"] == 0
    assert not tags.query(TagFilter(objects=["museum"]))
    assert not graph.text_index.search("museum")
    assert not any(score > 0 for _, score in vectors.search("museum", {retired}))
    assert images.read_bytes_by_ref(local) is None
    assert images.read_bytes_by_ref(shared) == b"shared"
    assert images.read_bytes_by_ref(archived) == b"archive"


def test_read_or_safety_update_during_scoring(tmp_path, monkeypatch):
    graph = GraphStore(str(tmp_path))
    cup = graph.add_node(old(190))
    lamp = graph.add_node(old(170, spatial_data=SpatialContext([ObjectCoord("L", "lamp")], "map")))
    graph.add_node(old(120))
    entered, resume = threading.Event(), threading.Event()

    def pause(*args):
        selected = select_deletions(*args)
        entered.set()
        assert resume.wait(5)
        return selected

    monkeypatch.setattr("memory_service.storage.graph_store.select_deletions", pause)
    start(graph, ForgetPolicy(2, 2))
    assert entered.wait(5)
    graph.record_access([cup, cup])
    graph.set_object_safety_note("L", "Do not move")
    resume.set()
    wait(graph)
    assert graph.all_ids() == [cup, lamp]
    assert GraphStore(str(tmp_path)).get_node(cup).access_count == 1


def test_pending_cleanup_recovers_after_failure(tmp_path):
    called = threading.Event()

    class Offline:
        available = False

        def delete_scene_nodes(self, ids):
            called.set()
            raise OSError("temporary outage")

    graph = GraphStore(str(tmp_path), milvus=Offline())
    gone = graph.add_node(old())
    live = graph.add_node(MemoryNode())
    start(graph, ForgetPolicy(1, 1))
    assert called.wait(5)
    graph.stop_forgetting()
    assert graph.pending_deletions() == [gone]
    assert graph.get_node(gone) is None and not graph.record_access([gone])
    calls = []

    class Online:
        def delete_scene_nodes(self, ids):
            calls.append(ids)

    graph = GraphStore(str(tmp_path), milvus=Online())
    assert graph.all_ids() == [live]
    start(graph, ForgetPolicy(1, 1))
    wait(graph)
    assert calls == [[gone]] and not graph.pending_deletions()
    assert GraphStore(str(tmp_path)).all_ids() == [live]


def test_unavailable_backend_does_not_block_later_writes(tmp_path):
    retry = threading.Event()

    class Offline:
        available = False

        def delete_scene_nodes(self, ids):
            if len(ids) == 2:
                retry.set()
            raise OSError("temporary outage")

    graph = GraphStore(str(tmp_path), milvus=Offline())
    graph.add_node(old())
    graph.add_node(MemoryNode())
    start(graph, ForgetPolicy(1, 1))
    graph.add_node(old())
    try:
        assert retry.wait(5)
        assert graph.all_ids() == [1]
        assert set(graph.pending_deletions()) == {0, 2}
    finally:
        graph.stop_forgetting()


def test_old_store_observation_window_survives_restart(tmp_path, monkeypatch):
    path = tmp_path / "graph_store.json"
    path.write_text(json.dumps({"nodes": [old(node_id=i).to_dict() for i in range(2)], "next_id": 2}))
    graph = GraphStore(str(tmp_path))
    start(graph, ForgetPolicy(1, 1))
    wait(graph)
    assert graph.count() == 2
    future = time.time_ns() + 31 * DAY
    monkeypatch.setattr(time, "time_ns", lambda: future)
    restored = GraphStore(str(tmp_path))
    start(restored, ForgetPolicy(1, 1))
    wait(restored)
    assert restored.all_ids() == [1]


def test_real_remember_protects_new_explicit_parent(tmp_path):
    graph = GraphStore(str(tmp_path))
    parent = graph.add_node(old(180))
    graph.add_node(old(90))
    tags, vectors = start(graph, ForgetPolicy(2, 2))
    pipe = RememberPipeline(graph, tags, vectors)
    req = RememberRequest("session", "test", LogRecord(msg="new"), parent_node_id=parent,
                          kv={"node_type": "fixed", "quality_score": "0.75"})
    child = asyncio.run(pipe.execute(req)).node_id
    wait(graph)
    assert graph.all_ids() == [parent, child]
    assert graph.get_parents(child) == [parent]
    assert graph.get_node(child).node_type == NodeType.FIXED
    assert graph.get_node(child).tags.quality_score == .75


def test_museum_capacity_boundary(tmp_path):
    """Load a prepared snapshot to avoid 11,999 full-store writes."""
    now = time.time_ns()
    rows = []
    for nid in range(11_999):
        category = ("exhibit" if nid < 8000 else "visitor" if nid < 10_000
                    else "safety" if nid < 10_500 else "inspection")
        kind = "skill" if nid < 800 else "fixed" if nid < 1000 else "long_term"
        rows.append(dict(node_id=nid, summary=f"{category} {nid}", node_type=kind,
                         created_at=now - 180 * DAY, tags={"task_type": category}))
    (tmp_path / "graph_store.json").write_text(json.dumps(
        dict(next_id=len(rows), nodes=rows, edges=[], legacy_access=None)))
    graph = GraphStore(str(tmp_path))
    start(graph, ForgetPolicy())
    assert graph.count() == 11_999 and graph._worker is None
    graph.record_access([1000])
    graph.add_node(MemoryNode(summary="inspection 11999"))
    assert graph.count() == 12_000 and not (tmp_path / "forget.json").exists()
    graph.add_node(MemoryNode(summary="new exhibit"))
    wait(graph)
    assert graph.count() == 11_500
    assert set(range(12_001)) - set(graph.all_ids()) == set(range(1001, 1502))
    assert GraphStore(str(tmp_path)).all_ids() == graph.all_ids()
