"""Gated plan write (stage → apply_verdict) tests for PtdlStore.

Covers the stage-3 memory write gate: staged plans stay invisible to the read
view until a goal verdict commits them, records a failure, or discards them.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_service.storage.ptdl_store import PtdlStore  # noqa: E402


class FakeMongo:
    available = True

    def __init__(self):
        self.plans = {}
        self.failures = {}

    def upsert_plan(self, entry):
        eid = entry.get("execution_id") or "eid"
        self.plans[eid] = dict(entry)

    def all_plans(self):
        return [dict(e) for e in self.plans.values()]

    def save_failure(self, execution_id, *, session_id="", boot_id="", query="",
                     failure_summary="", timestamp_ns=0):
        self.failures[execution_id] = {
            "_id": execution_id, "execution_id": execution_id,
            "session_id": session_id, "boot_id": boot_id, "query": query,
            "failure_summary": failure_summary, "timestamp_ns": timestamp_ns,
        }


class FakeMilvus:
    available = True

    def __init__(self):
        self.rows = {}

    def upsert(self, doc_id, vector, *, kind="scene", node_type="", timestamp=0):
        self.rows[doc_id] = (kind, list(vector))


class FakeEmbedder:
    def encode(self, text):
        return [float(len(text))]


def _store(tmp_path, *, mongo=None, milvus=None, embedder=None):
    return PtdlStore(path=str(tmp_path / "ptdl_store.json"),
                     mongo=mongo, milvus=milvus, embedder=embedder)


def _stage(store, sid="s1", pid="1", query="q"):
    store.stage(session_id=sid, plan_id=pid, query=query,
                description="d", steps=["1. [nav] go"], rtdl_plan='{"a":1}')


def test_staged_plan_is_invisible(tmp_path):
    store = _store(tmp_path)
    _stage(store)
    assert store.count() == 0
    assert store.list_all() == []
    assert store.search("q") == []


def test_achieved_commits_group_in_dispatch_order(tmp_path):
    store = _store(tmp_path)
    _stage(store, pid="1")
    _stage(store, pid="2")
    store.apply_verdict(execution_id="exec-1", goal_status="achieved",
                        session_id="s1", plan_ids=["2", "1"], question="q")
    assert store.count() == 1
    entry = store.list_all()[0]
    assert entry["execution_id"] == "exec-1"
    assert entry["goal_status"] == "achieved"
    # children follow the verdict's plan_ids order (dispatch order)
    assert [p["plan_id"] for p in entry["plans"]] == ["2", "1"]
    assert store._pending == {}


def test_failed_writes_failure_only(tmp_path):
    mongo = FakeMongo()
    store = _store(tmp_path, mongo=mongo)
    _stage(store)
    store.apply_verdict(execution_id="exec-f", goal_status="failed",
                        session_id="s1", plan_ids=["1"], question="q",
                        failure_summary="gripper failed")
    assert store.count() == 0  # no committed plan record
    assert "exec-f" in mongo.failures
    assert mongo.failures["exec-f"]["failure_summary"] == "gripper failed"
    assert mongo.failures["exec-f"]["query"] == "q"


def test_failed_writes_milvus_query_vector_only(tmp_path):
    milvus = FakeMilvus()
    embedder = FakeEmbedder()
    store = _store(tmp_path, milvus=milvus, embedder=embedder)
    _stage(store)
    store.apply_verdict(execution_id="exec-f", goal_status="failed",
                        session_id="s1", plan_ids=["1"], question="hello",
                        failure_summary="should not be embedded")
    assert "exec-f" in milvus.rows
    kind, vec = milvus.rows["exec-f"]
    assert kind == "plan"
    assert vec == [float(len("hello"))]  # embed(query) only, not the summary


def test_unknown_discards_staged(tmp_path):
    store = _store(tmp_path)
    _stage(store)
    store.apply_verdict(execution_id="exec-u", goal_status="unknown",
                        session_id="s1", plan_ids=["1"], question="q")
    assert store.count() == 0
    assert store._pending == {}


def test_achieved_incomplete_group_discards(tmp_path):
    store = _store(tmp_path)
    _stage(store, pid="1")
    # verdict names a plan never staged → conflict → discard, no partial commit
    store.apply_verdict(execution_id="exec-x", goal_status="achieved",
                        session_id="s1", plan_ids=["1", "2"], question="q")
    assert store.count() == 0
    assert store._pending == {}


def test_duplicate_verdict_is_idempotent(tmp_path):
    store = _store(tmp_path)
    _stage(store)
    kw = dict(execution_id="exec-1", goal_status="achieved",
              session_id="s1", plan_ids=["1"], question="q")
    store.apply_verdict(**kw)
    store.apply_verdict(**kw)
    assert store.count() == 1


def test_get_by_execution_id(tmp_path):
    store = _store(tmp_path)
    _stage(store)
    store.apply_verdict(execution_id="exec-1", goal_status="achieved",
                        session_id="s1", plan_ids=["1"], question="q")
    assert store.get_by_execution_id("exec-1") is not None
    assert store.get_by_execution_id("nope") is None


def test_find_exact_prefers_recent_achieved(tmp_path):
    store = _store(tmp_path)
    store.add("q", "d", ["1. [nav] go"], plan_id="1")  # legacy, no goal_status
    _stage(store, pid="2")
    store.apply_verdict(execution_id="exec-1", goal_status="achieved",
                        session_id="s1", plan_ids=["2"], question="q")
    assert store._find_exact("q")["goal_status"] == "achieved"


def test_add_sets_synthesized_execution_id(tmp_path):
    store = _store(tmp_path)
    store.add("q", "d", ["1. [nav] go"], plan_id="1")
    entry = store.list_all()[0]
    assert entry["execution_id"] == store._doc_id("q")


def test_poller_drain_applies_verdict(tmp_path):
    from memory_service.core import verdict_poller

    store = _store(tmp_path)
    _stage(store, pid="1")
    (tmp_path / "results").mkdir()
    (tmp_path / "requests").mkdir()
    (tmp_path / "requests" / "exec-1.json").write_text(json.dumps({
        "question": "q", "session_id": "s1", "plan_ids": ["1"],
    }))
    (tmp_path / "results" / "exec-1.json").write_text(json.dumps({
        "execution_id": "exec-1", "goal_status": "achieved",
        "failure_summary": "",
    }))
    verdict_poller._drain(store, tmp_path, set())
    assert store.count() == 1
    assert store.list_all()[0]["execution_id"] == "exec-1"
