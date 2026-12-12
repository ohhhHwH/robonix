"""Photographic-memory shot gating for the Scene Hook and VLM observer."""

import asyncio
import sys, os, time
from dataclasses import replace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import memory_service.vlm_observer as vlm_observer
from memory_service.constants import SHOT_MIN_INTERVAL_NS, SHOT_MIN_INTERVAL_S
from memory_service.core.remember import RememberPipeline
from memory_service.core.types import LogRecord, ObjectCoord, RememberRequest, SpatialContext
from memory_service.storage import text_index
from memory_service.storage.graph_store import GraphStore
from memory_service.storage.image_store import ImageStore
from memory_service.storage.tag_index import TagIndex
from memory_service.storage.vector_store import VectorStore
from memory_service.vlm_observer import VLMObserver


@pytest.fixture
def scene_shots(tmp_path, monkeypatch):
    graph = GraphStore(str(tmp_path / "graph"))
    images = ImageStore(str(tmp_path / "data" / "images"))
    index = text_index.TextIndex(str(tmp_path / "text_index.txt"))
    monkeypatch.setattr(text_index, "get_text_index", lambda: index)
    pipe = RememberPipeline(graph, TagIndex(), VectorStore(embedding_enabled=False), images)

    def save(timestamp, *objects, origin="map"):
        request = RememberRequest("scene-auto", "scene-auto", LogRecord(timestamp, "Info", "scene", "frame"),
                                  spatial=SpatialContext(origin=origin, objects=list(objects)),
                                  image_base64="ZnJhbWU=")
        return asyncio.run(pipe.save_scene_shot(request)).node_id

    return graph, images, save


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_frame_saves_each_new_id_once(scene_shots, tmp_path, reverse):
    graph, images, save = scene_shots
    plant = ObjectCoord("plant-A", "plant")
    other_plant = replace(plant, obj_id="plant-B")
    sofa = ObjectCoord("sofa-B", "sofa")
    old = save(1, plant)
    objects = [plant, other_plant, sofa, sofa]
    if reverse:
        objects.reverse()
    new = save(2, *objects)
    assert new != old
    assert sorted(o.obj_id for o in graph.get_node(new).spatial_data.objects) == ["plant-B", "sofa-B"]
    assert save(2, *reversed(objects)) == new
    assert save(3, sofa) == new
    assert graph.count() == 2 and images.count(old) == images.count(new) == 1
    assert graph.set_object_safety_note("sofa-B", "Lift with two people") == 1
    restored = GraphStore(str(tmp_path / "graph"))
    assert restored.list_mem_objects("sofa")["objects"][0]["obj_id"] == "sofa-B"
    assert {o.obj_id: o.safety_note for o in restored.get_node(new).spatial_data.objects} == {
        "sofa-B": "Lift with two people", "plant-B": ""}


def test_shared_frame_keeps_independent_shot_times_and_positions(scene_shots):
    graph, images, save = scene_shots
    sofa, door = ObjectCoord("s", "sofa"), ObjectCoord("d", "door")
    old = save(10, sofa, door)
    end = 10 + SHOT_MIN_INTERVAL_NS
    assert save(end, door) == old
    new = save(end + 1, door)
    assert new != old and graph.get_node(old).timestamp == 10
    assert images.count(old) == images.count(new) == 1
    moved = save(end + 2, replace(door, x=3))
    returned = save(end + 3, door)
    assert len({old, new, moved, returned}) == 4
    assert save(end + 2, replace(door, x=3)) == moved
    assert save(end + 4, door, origin="world") != returned


def test_anonymous_objects_match_only_when_unambiguous(scene_shots):
    graph, _, save = scene_shots
    cup = ObjectCoord("", "cup")
    old = save(1, cup)
    assert save(2, cup) == old
    assert save(3, replace(cup, obj_id="named")) != old
    ambiguous = save(4, cup, replace(cup, x=0.2))
    assert len(graph.get_node(ambiguous).spatial_data.objects) == 2
    assert save(5, cup) != ambiguous


class TestShotGate:
    def setup_method(self):
        self.obs = VLMObserver("key", "http://x", image_store=None,
                               memgraph_url="http://x")
        # Stub the VLM + HTTP boundary; record what the observer POSTs.
        self._orig_call = vlm_observer._call_vlm
        vlm_observer._call_vlm = lambda *a, **k: [
            {"label": "cup", "confidence": 0.9},
        ]
        self.posts = []
        self.obs._post = lambda payload: (self.posts.append(payload), 100)[1]

    def teardown_method(self):
        vlm_observer._call_vlm = self._orig_call

    def _wp(self):
        return {"x": 0.0, "y": 0.0, "z": 0.0}

    def test_constant_defaults_to_ten_minutes(self):
        assert SHOT_MIN_INTERVAL_S == 600.0
        assert SHOT_MIN_INTERVAL_NS == 600 * 1_000_000_000

    def test_same_shot_within_gate_is_skipped(self):
        wp = self._wp()
        self.obs._process(1, wp, "img")
        assert self.obs._nodes_created == 1

        # Immediate re-observation of the same label+segment → same shot.
        self.obs._process(1, wp, "img")
        assert self.obs._nodes_skipped == 1
        assert self.obs._nodes_created == 1   # unchanged — no new node
        assert self.obs._nodes_updated == 0   # and no image appended

    def test_past_gate_reuses_node_and_appends(self):
        wp = self._wp()
        self.obs._process(1, wp, "img")
        assert self.obs._nodes_created == 1

        # Rewind the recorded shot time past the gate.
        nid, _ = self.obs._seg_dedup[(1, "cup")]
        self.obs._seg_dedup[(1, "cup")] = (
            nid, time.time_ns() - SHOT_MIN_INTERVAL_NS - 1_000_000_000,
        )

        self.obs._process(1, wp, "img")
        assert self.obs._nodes_updated == 1   # reused + image appended
        assert self.obs._nodes_skipped == 0
        assert self.obs._nodes_created == 1   # still only one node

        # the append carried the parent node id of the existing node
        assert self.posts[-1]["parent_node_id"] == nid
        assert self.posts[-1]["kv"]["append_image_ref"] is True


# ── Runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback
    tests = [TestShotGate()]
    passed = failed = 0
    for obj in tests:
        cls_name = type(obj).__name__
        for name in dir(obj):
            if name.startswith("test_"):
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
