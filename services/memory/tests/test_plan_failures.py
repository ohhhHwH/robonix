# SPDX-License-Identifier: MulanPSL-2.0
"""Plan-failure storage + retrieval tests.

Covers the Demo 3 negative-example path: a failed plan stores only
``query`` + ``failure_summary`` (no RTDL tree) in Mongo ``plan_failures``
(keyed by execution_id), and its Milvus vector is keyed on ``sha1(query)``
with ``kind="plan_failure"`` so it joins the same vector index as successful
plans and is resolved back by query similarity.
"""

import os
import sys
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_service.storage.ptdl_store import PtdlStore  # noqa: E402
from memory_service.storage.mongo_backend import MongoBackend  # noqa: E402
from memory_service.storage.milvus_backend import MilvusBackend  # noqa: E402
from memory_service.storage.bge_embedder import BgeEmbedder  # noqa: E402
from memory_service.storage.embedding_config import EmbeddingModelConfig  # noqa: E402
from memory_service.core.fusion import FusedSearch  # noqa: E402


class _FakeMongo:
    """In-memory stand-in for MongoBackend's plan_failures surface."""

    def __init__(self):
        self.available = True
        self._failures = {}  # execution_id -> doc

    def save_failure(self, execution_id, query, failure_summary,
                     session_id="", boot_id="", timestamp_ns=0):
        self._failures[str(execution_id)] = {
            "execution_id": str(execution_id),
            "query": (query or "").strip(),
            "failure_summary": failure_summary or "",
            "session_id": session_id or "",
            "boot_id": boot_id or "",
            "timestamp_ns": int(timestamp_ns or 0),
        }
        return True

    def get_failure_by_key(self, key):
        for doc in self._failures.values():
            if MongoBackend._failure_key(doc["query"]) == str(key):
                return dict(doc)
        return None

    def all_failures(self):
        return [dict(d) for d in self._failures.values()]

    # ── PtdlStore.__init__ probes these on load ─────────────────────────
    def all_plans(self):
        return []

    def upsert_plan(self, entry):
        pass


class _FakeMilvus:
    """Recording stand-in for MilvusBackend."""

    def __init__(self):
        self.available = True
        self.upserts = []

    def upsert(self, doc_id, vector, *, kind="scene", node_type="", timestamp=0):
        self.upserts.append(dict(doc_id=str(doc_id), kind=kind,
                                 node_type=node_type, timestamp=int(timestamp or 0)))


class _FakeEmbedder:
    def encode(self, text):
        return [1.0, 0.0, 0.0]


def test_save_failure_writes_mongo_and_milvus_with_sha1_key(tmp_path):
    mongo, milvus, embedder = _FakeMongo(), _FakeMilvus(), _FakeEmbedder()
    ptdl = PtdlStore(path=str(tmp_path / "ptdl_store.json"),
                     mongo=mongo, milvus=milvus, embedder=embedder)
    query = "从入口到 4D 影院走 A 通道被围挡"
    ptdl.save_failure("exec-1", query, "A 通道被围挡，需折返改走 B 通道。")

    # Mongo: keyed by execution_id, only query + summary (no RTDL tree).
    assert mongo._failures["exec-1"]["query"] == query
    assert "rtdl_plan" not in mongo._failures["exec-1"]
    assert "plans" not in mongo._failures["exec-1"]

    # Milvus: doc_id = sha1(query) (not execution_id), kind = plan_failure.
    assert len(milvus.upserts) == 1
    row = milvus.upserts[0]
    assert row["doc_id"] == PtdlStore._doc_id(query)
    assert row["kind"] == "plan_failure"


def test_save_failure_idempotent_by_execution_id(tmp_path):
    mongo, milvus, embedder = _FakeMongo(), _FakeMilvus(), _FakeEmbedder()
    ptdl = PtdlStore(path=str(tmp_path / "ptdl_store.json"),
                     mongo=mongo, milvus=milvus, embedder=embedder)
    ptdl.save_failure("exec-1", "去 4D 影院", "第一次失败")
    ptdl.save_failure("exec-1", "去 4D 影院", "第二次失败（覆盖）")

    # Same execution_id → replace, not append.
    assert len(mongo._failures) == 1
    assert mongo._failures["exec-1"]["failure_summary"] == "第二次失败（覆盖）"


def test_get_failure_by_key_resolves_sha1(tmp_path):
    mongo, milvus, embedder = _FakeMongo(), _FakeMilvus(), _FakeEmbedder()
    ptdl = PtdlStore(path=str(tmp_path / "ptdl_store.json"),
                     mongo=mongo, milvus=milvus, embedder=embedder)
    query = "从入口到 4D 影院走 A 通道被围挡"
    ptdl.save_failure("exec-1", query, "A 通道被围挡")

    rec = ptdl.get_failure_by_key(PtdlStore._doc_id(query))
    assert rec is not None
    assert rec["failure_summary"] == "A 通道被围挡"
    assert ptdl.get_failure_by_key("nonexistent") is None


class _FakePtdl:
    """Minimal PtdlStore surface for FusedSearch._resolve."""

    def get_by_query_key(self, key):
        if key == "sha1-plan":
            return {"query": "从入口到 4D 影院走 B 通道", "timestamp_ns": 1}
        return None

    def get_failure_by_key(self, key):
        if key == "sha1-fail":
            return {"query": "从入口到 4D 影院走 A 通道被围挡",
                    "failure_summary": "A 通道被围挡", "timestamp_ns": 2}
        return None


def test_fused_resolve_distinguishes_plan_and_failure():
    fs = FusedSearch(ptdl=_FakePtdl())

    plan = fs._resolve("sha1-plan")
    assert plan["kind"] == "plan"
    assert plan["payload"]["query"] == "从入口到 4D 影院走 B 通道"

    failure = fs._resolve("sha1-fail")
    assert failure["kind"] == "plan_failure"
    assert failure["payload"]["failure_summary"] == "A 通道被围挡"


# ── End-to-end (real Mongo / Milvus / BGE-M3) — SKIP when unavailable ────

def _clear(mongo, milvus):
    if mongo.available:
        mongo.clear_plans()
        mongo.clear_failures()
    if milvus.available:
        milvus.clear_kind("plan")
        milvus.clear_kind("plan_failure")


class TestFailureE2E:
    """Real-backend round-trip; every test SKIPs (returns) when unavailable."""

    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        # A dedicated DB so the e2e run never touches the live `robonix_memory`.
        self.mongo = MongoBackend(db_name="robonix_memory_e2e")
        self.milvus = MilvusBackend(uri=os.path.join(self.tmp, "e2e.db"))
        self.bge = BgeEmbedder(EmbeddingModelConfig())
        _clear(self.mongo, self.milvus)
        self.ptdl = PtdlStore(path=os.path.join(self.tmp, "ptdl_store.json"),
                              mongo=self.mongo, milvus=self.milvus,
                              embedder=self.bge)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_failure_persists_and_ann_search_resolves(self):
        if not (self.mongo.available and self.milvus.available):
            return
        query = "从入口到 4D 影院走 A 通道被围挡"
        self.ptdl.save_failure("exec-1", query, "A 通道被围挡，改走 B 通道。")
        assert self.mongo.count_failures() == 1

        key = self.ptdl._doc_id(query)
        rec = self.ptdl.get_failure_by_key(key)
        assert rec is not None and rec["failure_summary"].startswith("A 通道")

        hits = self.milvus.search(self.bge.encode(query), top_k=5,
                                  kind="plan_failure")
        assert any(h["doc_id"] == key for h in hits), hits

    def test_similar_question_retrieves_success_and_failure(self):
        if not (self.mongo.available and self.milvus.available):
            return
        # Success (whole tree) + failure (summary only) for the same goal.
        self.ptdl.add(query="从入口到 4D 影院走 B 通道",
                      description="沿 B 通道前往 4D 影院",
                      steps=["1. [nav] 沿 B 通道直行", "2. [nav] 到达 4D 影院"],
                      plan_id="1")
        self.ptdl.save_failure("exec-1", "从入口到 4D 影院走 A 通道被围挡",
                               "A 通道被围挡，改走 B 通道。")

        import asyncio
        searcher = FusedSearch(milvus=self.milvus, ptdl=self.ptdl, bge=self.bge)
        result = asyncio.run(searcher.search(
            "去 4D 影院怎么走", top_k=10, domain="plan", routes=["vector"],
        ))
        kinds = {r.get("kind") for r in result["results"]}
        assert "plan" in kinds, result
        assert "plan_failure" in kinds, result
        failures = [r for r in result["results"] if r.get("kind") == "plan_failure"]
        assert failures[0]["plan_failure"]["failure_summary"].startswith("A 通道")
