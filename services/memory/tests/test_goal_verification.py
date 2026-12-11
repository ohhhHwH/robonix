"""Memory task completion, saved evidence and restart recovery."""

import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpx
import pytest
from PIL import Image

from memory_service.core import verification
from memory_service.storage.image_store import ImageStore
from memory_service.storage.ptdl_store import PtdlStore


QUESTION = "Put the glass on the blue tray."
ANSWER = "I placed it on the tray."


def tree(plan_id):
    ast = {"plan_id": plan_id, "root_index": 0, "nodes": [{"node_kind": "do"}]}
    return {"plan_id": plan_id, "status": "success", "steps": [plan_id],
            "description": plan_id, "rtdl_plan": json.dumps(ast)}


@pytest.fixture
def evidence(tmp_path):
    encoded = io.BytesIO()
    Image.new("RGB", (3, 2), "blue").save(encoded, format="JPEG")
    return (PtdlStore(str(tmp_path / "memory" / "ptdl_store.json")),
            ImageStore(str(tmp_path / "data" / "images")), encoded.getvalue())


def verdict(store, key):
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        record = store.get_by_query_key(key)
        if record.get("goal_status"):
            assert record["verification_pending"] is False
            return record
        time.sleep(0.01)
    pytest.fail("Memory did not write a verdict")


def test_duplicate_saves_share_the_frame_and_keep_dispatch_order(evidence):
    store, images, jpeg = evidence
    store.record_execution("s", "T1", QUESTION, [tree("2")])
    store.record_execution("s", "T1", QUESTION, [tree("10")])
    store.add(QUESTION, "old plan", ["step"])
    capture = Mock(return_value=(jpeg, 123))
    started, release = threading.Event(), threading.Event()

    def judge(query, answer, saved):
        started.set()
        assert release.wait(4)
        assert (query, answer) == (QUESTION, ANSWER)
        assert [(meta["role"], data) for meta, data in saved["images"]] == [("current", jpeg)]
        return "achieved", "The glass is on the blue tray."

    judge_spy = Mock(side_effect=judge)
    worker = verification.GoalVerification(store, images, capture, judge_spy)
    worker.start()
    try:
        args = ("s", "T1", QUESTION, [tree("10"), tree("2")], ANSWER)
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(worker.save, *args) for _ in range(2)]
            key, duplicate = [call.result(timeout=3) for call in calls]
        assert key == duplicate and started.wait(2)
        record = store.get_by_query_key(key)
        assert record["verification_pending"] and record["frame_ts"] == 123
        assert images.read_bytes_by_ref(record["image_ref"]) == jpeg
        assert [p["plan_id"] for p in record["plans"]] == ["10", "2"]
        store.record_execution("s", "T1", QUESTION, [tree("late")])
        assert store.get_by_query_key(key)["plans"] == record["plans"]
        assert store.search(QUESTION, replay_only=True) == []
        release.set()
        assert verdict(store, key)["goal_status"] == "achieved"
        assert [r["execution_id"] for r in store.search(QUESTION, replay_only=True)] == [key]
        capture.assert_called_once_with()
        assert judge_spy.call_count == 1
    finally:
        release.set()
        worker.stop()


@pytest.mark.parametrize("result", ["achieved", "failed", "unknown"])
def test_restart_verifies_only_the_saved_image_and_never_reopens_a_verdict(evidence, result):
    store, images, jpeg = evidence
    capture = Mock(return_value=(jpeg, 77))
    writer = verification.GoalVerification(store, images, capture)
    key = writer.save("s1", "T1", QUESTION, [tree("1")], ANSWER)
    other = writer.save("s2", "T1", QUESTION, [tree("2")], "A different reply.")
    assert key != other
    reopened = PtdlStore(store.path)
    judge = Mock(return_value=(result, "Visible evidence"))
    no_capture = Mock(side_effect=AssertionError("restart must keep the original image"))
    worker = verification.GoalVerification(reopened, images, no_capture, judge)
    worker.start()
    try:
        assert verdict(reopened, key)["goal_status"] == result
        assert verdict(reopened, other)["final_text"] == "A different reply."
        assert worker.save("s1", "T1", QUESTION, [tree("late")], "late") == key
        assert reopened.get_by_query_key(key)["final_text"] == ANSWER
        assert len(reopened.search(QUESTION, replay_only=True)) == (2 if result == "achieved" else 0)
        assert judge.call_count == 2
        no_capture.assert_not_called()
    finally:
        worker.stop()


@pytest.mark.parametrize("failure", ["camera", "missing", "changed", "answer", "invalid_verdict"])
def test_unusable_evidence_is_unknown(evidence, failure):
    store, images, jpeg = evidence
    capture = Mock(side_effect=TimeoutError("camera timeout")) if failure == "camera" else Mock(return_value=(jpeg, 2))
    judge = Mock(side_effect=ValueError("invalid verdict"))
    worker = verification.GoalVerification(store, images, capture, judge)
    key = worker.save("s", "T1", QUESTION, [tree("1")], "" if failure == "answer" else ANSWER)
    if failure in ("missing", "changed"):
        path = Path(images.root).parent.parent / store.get_by_query_key(key)["image_ref"]
        if failure == "missing":
            path.unlink()
        else:
            path.write_bytes(b"another frame")
    worker.start()
    try:
        record = verdict(store, key)
        assert record["goal_status"] == "unknown" and record["goal_reason"]
        assert judge.call_count == (0 if failure == "answer" else 2)
        if failure in ("camera", "missing", "changed"):
            evidence = judge.call_args.args[2]
            assert not evidence["images"] and evidence["missing"][0]["role"] == "current"
    finally:
        worker.stop()


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "localhost", "LOCALHOST.", "[::1]", "[::ffff:127.0.0.1]"])
def test_local_vlm_receives_the_two_texts_and_one_original_jpeg(monkeypatch, evidence, host):
    _, _, jpeg = evidence
    captured = {}

    def endpoint(self, request):
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"goal_status":"failed","reason":"Tray is empty."}'}}]})

    monkeypatch.setattr(verification, "_vlm_config", lambda: {
        "base_url": f"http://{host}:9000/v1", "model": "stub", "api_key": "", "requires_key": False})
    monkeypatch.setenv("all_proxy", "socks://proxy.invalid:1080")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1,::1")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", endpoint)
    monkeypatch.delenv("ROBONIX_LLM_METRICS_DIR", raising=False)
    meta = {"role": "current", "media_type": "image/jpeg"}
    evidence = {"images": [(meta, jpeg)], "texts": [], "missing": []}
    assert verification.judge_goal(QUESTION, ANSWER, evidence) == ("failed", "Tray is empty.")
    text, label, image = captured["messages"][1]["content"]
    assert json.loads(label["text"]) == meta
    assert json.loads(text["text"]) == {"query": QUESTION, "final_text": ANSWER, "searches": [], "missing": []}
    prefix, data = image["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/jpeg;base64" and base64.b64decode(data) == jpeg


def test_single_camera_snapshot_preserves_jpeg_and_timestamp(monkeypatch, evidence):
    import robonix_api

    _, _, jpeg = evidence
    atlas = MagicMock()
    atlas.find_capability.return_value = [SimpleNamespace(provider_id="camera")]
    channel = atlas.connect_channel.return_value.__enter__.return_value
    stamp = SimpleNamespace(sec=9, nanosec=5)
    channel.call.return_value.image = SimpleNamespace(data=jpeg, encoding="jpeg",
                                                      header=SimpleNamespace(stamp=stamp))
    monkeypatch.setattr(robonix_api, "ATLAS", atlas)
    assert verification.capture_frame("memory") == (jpeg, 9_000_000_005)
    channel.call.assert_called_once_with({}, timeout=5)
    atlas.find_unique_capability.assert_not_called()


def test_scope_replan_rotation_abort_and_restart(evidence):
    store, images, jpeg = evidence
    writer = verification.GoalVerification(store, images, lambda: (jpeg, 77))
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()

    def record(plan, tag, image=False, task=None):
        writer.searches.record(dict(session_id="S", task_id=task, plan_id=plan, call_id=plan + ":0"),
                               dict(query="sofa", text=tag, vlm_qa=image,
                                    images=[dict(url=url, node_id=12, frame_ts=8)] if image else []),
                               time.time_ns())

    record("p", "look 1", True)
    record("other", "unrelated")
    record("p", "look 2", True)
    writer.save_round("S", "T", QUESTION, [tree("p")])
    writer.discard("S", "Other", ["other"])
    record("other", "late")
    record("replan", "text reply")
    record("direct", "safety note", task="T")
    reopened = PtdlStore(store.path)
    judge = Mock(return_value=("achieved", "Supported by the past observation."))
    final = verification.GoalVerification(reopened, images, lambda: (jpeg, 90), judge)
    key = final.save("S", "T", QUESTION, [tree("p"), tree("replan")], ANSWER)
    final.start()
    try:
        saved = verdict(reopened, key)
        archive = saved["verification_evidence"]
        assert [r["text"] for r in archive["texts"]] == ["look 1", "look 2", "text reply", "safety note"]
        assert [i["role"] for i in archive["images"]] == ["current", "history"]
        assert [s["search_index"] for s in archive["images"][1]["sources"]] == [0, 1]
        assert [(m["role"], b) for m, b in judge.call_args.args[2]["images"]] == [("current", jpeg), ("history", jpeg)]
        assert saved["verification_attempts"][0]["image_refs"] == [i["ref"] for i in archive["images"]]
        final.discard("S", "T", ["p"])
        record("p", "late completion")
        with final.searches.transaction() as db:
            assert db.execute("SELECT COUNT(*) FROM searches").fetchone()[0] == 0
        assert reopened.get_by_query_key(key) is saved
    finally:
        final.stop()


def test_failed_archive_keeps_search_and_orphans_expire(evidence, monkeypatch):
    store, images, jpeg = evidence
    worker = verification.GoalVerification(store, images, lambda: (jpeg, 77))
    payload = dict(query="chair", text="by the window", vlm_qa=False, images=[])
    scope = dict(session_id="s", task_id="T", call_id="call")
    worker.searches.record(scope, dict(payload), time.time_ns())
    worker.searches.record(dict(scope, task_id="orphan"), dict(payload), 1)
    worker.searches.expire()
    with monkeypatch.context() as m:
        m.setattr(store, "record_execution", Mock(side_effect=OSError("full")))
        with pytest.raises(OSError):
            worker.save("s", "T", QUESTION, [], ANSWER)
    key = worker.save("s", "T", QUESTION, [], ANSWER)
    assert store.get_by_query_key(key)["verification_evidence"]["texts"][0]["text"] == "by the window"
    with worker.searches.transaction() as db:
        assert db.execute("SELECT COUNT(*) FROM searches").fetchone()[0] == 0


def test_refiled_and_resumed_messages_keep_their_own_searches(evidence):
    store, images, jpeg = evidence
    worker = verification.GoalVerification(store, images, lambda: (jpeg, 1))

    def note(message, text):
        scope = dict(session_id="s", task_id="T1", message_id=message, plan_id="notes", call_id=message)
        worker.searches.record(scope, dict(query="cup", text=text, vlm_qa=False, images=[]), time.time_ns())

    note("m1", "interrupted work")
    note("m2", "refiled under T2")
    worker.discard("s", "T1", ["old"], ["m1"])
    note("m1", "late")
    old = worker.save("s", "T1", QUESTION, [tree("old")], ANSWER, ["m1"])
    assert store.get_by_query_key(old) is None
    note("m3", "resumed T1")
    key = worker.save("s", "T1", QUESTION, [], ANSWER, ["m1", "m3"])
    other = worker.save("s", "T2", QUESTION, [], ANSWER, ["m2"])
    assert [r["text"] for r in store.get_by_query_key(key)["verification_evidence"]["texts"]] == ["resumed T1"]
    assert [r["text"] for r in store.get_by_query_key(other)["verification_evidence"]["texts"]] == ["refiled under T2"]


def test_text_only_answer_cannot_shadow_an_earlier_replay(evidence):
    store, _, _ = evidence
    for task, plans in [("old", [tree("p")]), ("new", [])]:
        record = store.record_execution("s", task, QUESTION, plans, ANSWER)
        store.update_execution(record, goal_status="achieved")
    assert store.search(QUESTION, top_k=1)[0]["task_id"] == "new"
    assert store.search(QUESTION, top_k=1, replay_only=True)[0]["task_id"] == "old"
