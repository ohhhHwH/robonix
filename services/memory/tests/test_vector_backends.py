"""End-to-end tests for the real Mongo / Milvus / BGE-M3 backends.

These are the "有依赖环境" tests the Phase-0 TESTS.md flagged as 待补.  They
exercise the real storage paths the graceful-degradation smoke cannot reach:

  - MongoBackend   — connect, node/edge/plan persistence, image Binary round-trip
  - MilvusBackend  — collection create, upsert, ANN search, scalar filters
  - BgeEmbedder     — BGE-M3 (or hash fallback) encode → 1024-dim
  - GraphStore/PtdlStore/ImageStore wired to all three

Preconditions (run once, outside this file):

    pip install pymongo "memsearch[onnx]"
    docker run -d --name mongo-e2e -p 27017:27017 mongo:7

When any backend is unavailable the run SKIPs (exit 0) rather than failing, so
the file stays safe to run in a bare environment.

Run:

    cd services/memory
    ../rbnx-build/venv/bin/python tests/test_vector_backends.py
"""

import os
import sys
import tempfile
import shutil
import time
from contextlib import contextmanager
from unittest import SkipTest, TestCase
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_service.core.forget import DAY, ForgetPolicy  # noqa: E402
from memory_service.core.types import CausalEdge, LogRecord, MemoryNode, NodeType, TagSet  # noqa: E402
from memory_service.storage.mongo_backend import MongoBackend  # noqa: E402
from memory_service.storage.milvus_backend import COLLECTION, MilvusBackend  # noqa: E402
from memory_service.storage.bge_embedder import BgeEmbedder  # noqa: E402
from memory_service.storage.embedding_config import EmbeddingModelConfig  # noqa: E402
from memory_service.storage.graph_store import GraphStore  # noqa: E402
from memory_service.storage.image_store import ImageStore  # noqa: E402
from memory_service.storage.ptdl_store import PtdlStore  # noqa: E402
from memory_service.storage.tag_index import TagIndex  # noqa: E402
from memory_service.storage.vector_store import VectorStore  # noqa: E402

# A dedicated DB so the e2e run never touches the live `robonix_memory` data.
TEST_DB = "robonix_memory_e2e"

# Tiny stand-in for a JPEG frame — only byte-for-byte round-trip matters here.
_FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 128 + b"\xff\xd9"


def _clear_all(mongo, milvus):
    """Reset all three collections so each test starts clean."""
    if mongo.available:
        mongo.clear_scene()
        mongo.clear_edges()
        mongo.clear_plans()
    if milvus.available:
        milvus.clear_kind("scene")
        milvus.clear_kind("plan")


class TestBackendAvailability:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.mongo = MongoBackend(db_name=TEST_DB)
        self.milvus = MilvusBackend(uri=os.path.join(self.tmp, "e2e.db"))
        self.bge = BgeEmbedder(EmbeddingModelConfig())

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mongo_available(self):
        assert self.mongo.available, "mongod not reachable at 127.0.0.1:27017"

    def test_milvus_available(self):
        assert self.milvus.available, "milvus-lite failed to open"

    def test_bge_dimension_1024(self):
        # Real model or hash fallback, the contract is a 1024-dim vector.
        assert self.bge.dim == 1024
        vec = self.bge.encode("pick up the red cup")
        assert len(vec) == 1024
        assert any(v != 0.0 for v in vec)


class TestMongoImageRoundtrip:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.mongo = MongoBackend(db_name=TEST_DB)
        self.milvus = MilvusBackend(uri=os.path.join(self.tmp, "e2e.db"))
        _clear_all(self.mongo, self.milvus)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_image_binary_roundtrip(self):
        if not self.mongo.available:
            return
        node = MemoryNode(summary="img node")
        self.mongo.upsert_node(node)
        nid = node.node_id

        n = self.mongo.push_image(nid, _FAKE_JPEG)
        assert n == 1
        assert self.mongo.image_count(nid) == 1

        imgs = self.mongo.get_images(nid)
        assert len(imgs) == 1
        assert imgs[0] == _FAKE_JPEG

        # The image field is excluded from the default node projection.
        lean = self.mongo.get_node(nid)
        assert lean is not None
        assert lean.image_refs == ["mongo:0:0"]


class TestGraphMilvusSync:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.mongo = MongoBackend(db_name=TEST_DB)
        self.milvus = MilvusBackend(uri=os.path.join(self.tmp, "e2e.db"))
        self.bge = BgeEmbedder(EmbeddingModelConfig())
        _clear_all(self.mongo, self.milvus)
        self.graph = GraphStore(
            data_dir=self.tmp, mongo=self.mongo, milvus=self.milvus, embedder=self.bge
        )

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_add_node_persists_mongo_and_milvus(self):
        if not (self.mongo.available and self.milvus.available):
            return
        nid = self.graph.add_node(MemoryNode(
            summary="pick up the red cup in the kitchen",
            summary_zh="在厨房拿起红色杯子",
            summary_en="pick up the red cup in the kitchen",
            node_type=NodeType.SHORT_TERM,
        ))
        assert self.mongo.count_scene() == 1
        got = self.mongo.get_node(nid)
        assert got is not None and got.summary.startswith("pick up")

        # ANN search (forces a flush) should surface the fresh node.
        hits = self.milvus.search(self.bge.encode("red cup kitchen"), top_k=5)
        assert any(h["doc_id"] == str(nid) for h in hits), hits

    def test_promote_stable_id_updates_node_type_scalar(self):
        if not (self.mongo.available and self.milvus.available):
            return
        nid = self.graph.add_node(MemoryNode(
            summary="short-lived observation", node_type=NodeType.SHORT_TERM,
        ))
        out = self.graph.promote_to_long_term(nid)
        assert out == nid  # stable _id — no renumbering
        assert self.graph.get_node(nid).node_type == NodeType.LONG_TERM

        # The node_type scalar filter must now see it under long_term.
        hits = self.milvus.search(
            self.bge.encode("observation"),
            top_k=5, kind="scene", node_type="long_term",
        )
        assert any(h["doc_id"] == str(nid) for h in hits), hits

    def test_rebuild_milvus_restores_vectors(self):
        if not (self.mongo.available and self.milvus.available):
            return
        nid = self.graph.add_node(MemoryNode(
            summary="rebuild me later",
            summary_zh="稍后重建", summary_en="rebuild me later",
        ))
        self.milvus.clear_kind("scene")
        # Fresh/empty Milvus must catch up from Mongo via re-embed.
        n_rebuilt = self.graph.rebuild_milvus()
        assert n_rebuilt >= 1
        hits = self.milvus.search(self.bge.encode("rebuild"), top_k=5)
        assert any(h["doc_id"] == str(nid) for h in hits), hits


class TestLegacyGridVector:
    def test_old_pose_grid_vector_cannot_displace_a_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = MilvusBackend(os.path.join(tmp, "legacy.db"), dim=2)
            if not index.available:
                raise SkipTest("Milvus Lite unavailable")
            graph = GraphStore(tmp)
            grid = graph.add_node(MemoryNode(node_type=NodeType.PLACE, raw_log=LogRecord(tag="pose_grid"),
                                             summary_zh="历史网格说明"))
            place = graph.add_node(MemoryNode(node_type=NodeType.PLACE, summary="lobby"))
            index.upsert(str(place), [0., 1.], node_type="place")
            for error in (RuntimeError("delete unavailable"), None):
                index.upsert(str(grid), [1., 0.], node_type="place")
                assert index.search([1., 0.], kind="scene", top_k=1)[0]["doc_id"] == str(grid)
                with patch.object(index._client, "delete", wraps=index._client.delete, side_effect=error):
                    loaded = GraphStore(tmp, milvus=index)
                assert loaded.get_node(grid).summary_zh == "历史网格说明"
                assert index.search([1., 0.], kind="scene", top_k=1)[0]["doc_id"] == str(place)
            assert not index._client.get(COLLECTION, str(grid), consistency_level="Strong")


@contextmanager
def _temporary_mongo():
    db = f"{TEST_DB}_{uuid4().hex}"
    mongo = MongoBackend(db_name=db)
    if not mongo.available:
        raise SkipTest("MongoDB unavailable")
    try:
        yield mongo
    finally:
        mongo._client.drop_database(db)
        mongo.close()


class TestSceneDeletion(TestCase):
    def test_unavailable_backend_cannot_confirm_deletion(self):
        with patch.object(MongoBackend, "_connect"), patch.object(MilvusBackend, "_connect"):
            with self.assertRaises(RuntimeError):
                MongoBackend().delete_nodes([1])
            with self.assertRaises(RuntimeError):
                MilvusBackend().delete_scene_nodes([1])

    def test_access_and_deletion_leave_other_nodes_and_plans_intact(self):
        with _temporary_mongo() as mongo:
            for node_id in range(4):
                mongo.upsert_node(MemoryNode(node_id=node_id, last_access=20))
            mongo.upsert_node(MemoryNode(node_id=3, causal_chain=[0, 2, 1]))
            mongo.upsert_plan({"query": "retain"})
            mongo.upsert_edges([CausalEdge(0, 2), CausalEdge(2, 1), CausalEdge(2, 3)])
            mongo.record_access([0, 0, 2, 99], 10)
            assert mongo.get_node(0).access_count == 1
            assert mongo.get_node(0).last_access == 20
            assert mongo.get_node(99) is None
            mongo.record_access([2], 30)
            mongo.delete_nodes([0, 1])
            mongo.delete_nodes([0, 1])
            assert {n.node_id for n in mongo.all_nodes()} == {2, 3}
            assert mongo.get_node(2).access_count == 2
            assert mongo.get_node(2).last_access == 30
            assert mongo.get_node(3).causal_chain == [2]
            assert [(e.from_node_id, e.to_node_id) for e in mongo.all_edges()] == [(2, 3)]
            assert mongo.get_plan("retain") is not None

    def test_overflow_cleans_scene_and_survives_restart(self):
        with _temporary_mongo() as mongo, tempfile.TemporaryDirectory() as tmp:
            index = MilvusBackend(os.path.join(tmp, "overflow.db"), dim=2)
            if not index.available:
                raise SkipTest("Milvus Lite unavailable")
            graph = GraphStore(tmp, mongo=mongo, milvus=index)
            tags = TagIndex()
            vectors = VectorStore(embedding_enabled=False)
            images = ImageStore(os.path.join(tmp, "data", "images"), mongo=mongo)
            old = time.time_ns() - 180 * DAY

            def add(text, kind=NodeType.LONG_TERM):
                node = MemoryNode(summary=text, created_at=old, node_type=kind,
                                  tags=TagSet(), embedding=[1., 0.])
                nid = graph.add_node(node)
                tags.insert(nid, node.tags)
                vectors.insert(nid, node.embedding, text)
                return nid

            stale = add("expired display")
            fixed = add("floor plan", NodeType.FIXED)
            graph.add_edge(fixed, stale)
            images.save(stale, _FAKE_JPEG)
            mongo.upsert_plan({"query": "retain"})
            plan_key = PtdlStore._doc_id("retain")
            index.upsert(plan_key, [0., 1.], kind="plan")
            assert mongo.image_count(stale) == 1 and len(mongo.all_edges()) == 1
            assert str(stale) in {h["doc_id"] for h in index.search([1., 0.])}
            graph.start_forgetting(ForgetPolicy(capacity=2, target=2, threshold=.4),
                                   tags=tags, vectors=vectors, images=images)
            try:
                assert graph.get_node(stale) is not None
                with graph.write_batch():
                    recent = add("current display")
                    graph.record_access([recent, recent])
                worker = graph._worker
                if worker is not None:
                    worker.join(timeout=10)
                    assert not worker.is_alive()
            finally:
                graph.stop_forgetting()

            assert not graph.pending_deletions()
            assert tags.get_tags(stale) is None and tags.count() == vectors.count() == 2
            assert mongo.get_node(stale) is None and not mongo.all_edges()
            assert mongo.get_plan("retain") is not None
            assert {h["doc_id"] for h in index.search([1., 0.])} == {str(fixed), str(recent), plan_key}
            restored = GraphStore(tmp, mongo=mongo, milvus=index)
            assert set(restored.all_ids()) == {fixed, recent}
            assert restored.get_node(recent).access_count == 1
            assert set(GraphStore(tmp).all_ids()) == {fixed, recent}

    def test_pending_scene_ids_excluded_before_top_k(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = MilvusBackend(os.path.join(tmp, "delete.db"), dim=2)
            if not index.available:
                raise SkipTest("Milvus Lite unavailable")
            index.upsert("0", [1., 0.])
            index.upsert("1", [0., 1.])
            index.upsert("2", [1., 0.], kind="plan")
            with patch.object(index._client, "delete", side_effect=OSError("unavailable")):
                with self.assertRaises(OSError):
                    index.delete_scene_nodes([0, 2])
            hits = index.search([1., 0.], top_k=1, kind="scene", exclude_scene_ids=[0, 2])
            assert [h["doc_id"] for h in hits] == ["1"]
            assert index.search([1., 0.], top_k=1, exclude_scene_ids=[0, 2])[0]["doc_id"] == "2"
            index.delete_scene_nodes([0, 2])
            index.delete_scene_nodes([0, 2])
            assert {h["doc_id"] for h in index.search([1., 0.])} == {"1", "2"}


class TestPtdlMilvusSync:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.mongo = MongoBackend(db_name=TEST_DB)
        self.milvus = MilvusBackend(uri=os.path.join(self.tmp, "e2e.db"))
        self.bge = BgeEmbedder(EmbeddingModelConfig())
        _clear_all(self.mongo, self.milvus)
        self.ptdl = PtdlStore(
            path=os.path.join(self.tmp, "ptdl_store.json"),
            mongo=self.mongo, milvus=self.milvus, embedder=self.bge,
        )

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_plan_persists_mongo_and_milvus(self):
        if not (self.mongo.available and self.milvus.available):
            return
        self.ptdl.add(
            query="去厨房拿可乐",
            description="navigate then grasp",
            steps=["1. navigate to kitchen", "2. grasp cola"],
            plan_id="1",
        )
        assert self.mongo.count_plans() == 1
        key = self.ptdl._doc_id("去厨房拿可乐")
        assert self.ptdl.get_by_query_key(key) is not None

        hits = self.milvus.search(
            self.bge.encode("去厨房拿可乐"), top_k=5, kind="plan",
        )
        assert any(h["doc_id"] == key for h in hits), hits


# ── Runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback

    # Report what the environment actually provides before running anything.
    probe_mongo = MongoBackend(db_name=TEST_DB)
    probe_milvus = MilvusBackend(uri=os.path.join(tempfile.mkdtemp(), "probe.db"))
    probe_bge = BgeEmbedder(EmbeddingModelConfig())
    print("backends: mongo=%s milvus=%s bge_semantic=%s (dim=%d)" % (
        probe_mongo.available,
        probe_milvus.available,
        probe_bge.is_semantic,
        probe_bge.dim,
    ))
    if not (probe_mongo.available and probe_milvus.available):
        print("SKIP: Mongo/Milvus unavailable — run mongod and install deps first")
        sys.exit(0)

    classes = [
        TestBackendAvailability(),
        TestMongoImageRoundtrip(),
        TestGraphMilvusSync(),
        TestLegacyGridVector(),
        TestSceneDeletion(),
        TestPtdlMilvusSync(),
    ]
    passed = failed = skipped = 0
    for obj in classes:
        cls_name = type(obj).__name__
        for name in dir(obj):
            if not name.startswith("test_"):
                continue
            try:
                if hasattr(obj, "setup_method"):
                    obj.setup_method()
                getattr(obj, name)()
                if hasattr(obj, "teardown_method"):
                    obj.teardown_method()
                print(f"  PASS {cls_name}.{name}")
                passed += 1
            except Exception:
                print(f"  FAIL {cls_name}.{name}")
                traceback.print_exc()
                failed += 1
                if hasattr(obj, "teardown_method"):
                    obj.teardown_method()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
