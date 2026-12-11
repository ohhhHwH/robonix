"""Tests for GraphStore — node CRUD, edges, persistence, promote."""

import sys, os, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_service.core.types import MemoryNode, NodeType, LogRecord, TagSet, SpatialContext, ObjectCoord
from memory_service.storage.graph_store import GraphStore


class TestNodeCRUD:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.store = GraphStore(data_dir=self.tmp)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_add_and_get(self):
        n = MemoryNode(summary="test node")
        nid = self.store.add_node(n)
        assert nid >= 0
        got = self.store.get_node(nid)
        assert got is not None
        assert got.summary == "test node"

    def test_add_multiple_ids_increment(self):
        ids = []
        for i in range(5):
            n = MemoryNode(summary=f"node {i}")
            ids.append(self.store.add_node(n))
        assert len(set(ids)) == 5
        assert self.store.count() == 5

    def test_get_nodes_batch(self):
        ids = [self.store.add_node(MemoryNode(summary=f"n{i}")) for i in range(3)]
        nodes = self.store.get_nodes(ids)
        assert len(nodes) == 3

    def test_get_node_missing(self):
        assert self.store.get_node(99999) is None

    def test_update_node(self):
        nid = self.store.add_node(MemoryNode(summary="v1", weight=0.5, version=1))
        updated = MemoryNode(node_id=nid, summary="v2", weight=0.8, version=1)
        self.store.update_node(nid, updated)
        got = self.store.get_node(nid)
        assert got.summary == "v2"
        assert got.weight == 0.8
        assert got.version == 2  # incremented

    def test_update_version_conflict(self):
        nid = self.store.add_node(MemoryNode(summary="orig", version=1))
        updated = MemoryNode(node_id=nid, summary="new", version=2)  # wrong version
        try:
            self.store.update_node(nid, updated)
            assert False, "should have raised"
        except ValueError as e:
            assert "Version conflict" in str(e)

    def test_remove_node(self):
        nid = self.store.add_node(MemoryNode(summary="gone"))
        assert self.store.remove_node(nid) is True
        assert self.store.get_node(nid) is None
        assert self.store.count() == 0

    def test_remove_node_missing(self):
        assert self.store.remove_node(99999) is False


class TestNodeListing:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.store = GraphStore(data_dir=self.tmp)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_list_by_type(self):
        for i in range(3):
            n = MemoryNode(summary=f"short {i}", node_type=NodeType.SHORT_TERM)
            self.store.add_node(n)
        n = MemoryNode(summary="long", node_type=NodeType.LONG_TERM)
        self.store.add_node(n)

        shorts = self.store.list_by_type(NodeType.SHORT_TERM)
        assert len(shorts) == 3
        longs = self.store.list_by_type(NodeType.LONG_TERM)
        assert len(longs) == 1

    def test_list_by_time(self):
        import time as _time
        base = _time.time_ns()
        for i in range(3):
            n = MemoryNode(summary=f"t{i}", timestamp=base + i * 1_000_000_000)
            self.store.add_node(n)

        results = self.store.list_by_time(base, base + int(1.5 * 1_000_000_000))
        assert len(results) == 2  # t0, t1; t2 at base+2s is beyond base+1.5s


class TestEdges:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.store = GraphStore(data_dir=self.tmp)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_add_and_query_edges(self):
        n1 = self.store.add_node(MemoryNode(summary="parent"))
        n2 = self.store.add_node(MemoryNode(summary="child"))
        self.store.add_edge(n1, n2)

        assert self.store.get_children(n1) == [n2]
        assert self.store.get_parents(n2) == [n1]

    def test_edge_updates_causal_chain(self):
        n1 = self.store.add_node(MemoryNode(summary="A"))
        n2 = self.store.add_node(MemoryNode(summary="B"))
        self.store.add_edge(n1, n2)
        child = self.store.get_node(n2)
        assert n1 in child.causal_chain

    def test_get_all_edges(self):
        n1 = self.store.add_node(MemoryNode(summary="A"))
        n2 = self.store.add_node(MemoryNode(summary="B"))
        n3 = self.store.add_node(MemoryNode(summary="C"))
        self.store.add_edge(n1, n2)
        self.store.add_edge(n1, n3)
        edges = self.store.get_all_edges()
        assert len(edges) == 2

    def test_edge_missing_node_raises(self):
        n1 = self.store.add_node(MemoryNode(summary="exists"))
        try:
            self.store.add_edge(n1, 99999)
            assert False
        except ValueError:
            pass

    def test_remove_node_cleans_edges(self):
        n1 = self.store.add_node(MemoryNode(summary="A"))
        n2 = self.store.add_node(MemoryNode(summary="B"))
        self.store.add_edge(n1, n2)
        self.store.remove_node(n2)
        assert self.store.get_children(n1) == []


class TestPersistence:
    def test_save_and_reload(self):
        tmp = tempfile.mkdtemp()
        try:
            s1 = GraphStore(data_dir=tmp)
            n1 = s1.add_node(MemoryNode(summary="persisted"))
            n2 = s1.add_node(MemoryNode(summary="child"))
            s1.add_edge(n1, n2)

            # Reload
            s2 = GraphStore(data_dir=tmp)
            assert s2.count() == 2
            got = s2.get_node(n1)
            assert got.summary == "persisted"
            assert s2.get_children(n1) == [n2]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestPromote:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.store = GraphStore(data_dir=self.tmp)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_promote_short_to_long(self):
        nid = self.store.add_node(MemoryNode(summary="short", node_type=NodeType.SHORT_TERM))
        new_id = self.store.promote_to_long_term(nid)
        assert new_id == nid  # stable _id — promote no longer renumbers
        pn = self.store.get_node(new_id)
        assert pn.node_type == NodeType.LONG_TERM
        assert self.store.get_node(nid) is not None

    def test_promote_rewrites_child_causal_chain(self):
        """Stable-id promote keeps the parent id; children keep referencing it."""
        # parent → child: causal edge + causal_chain in child
        parent_id = self.store.add_node(MemoryNode(summary="parent",
                                                    node_type=NodeType.SHORT_TERM))
        child = MemoryNode(summary="child", node_type=NodeType.SHORT_TERM)
        child_id = self.store.add_node(child)
        self.store.add_edge(parent_id, child_id)

        # Verify initial state
        child_node = self.store.get_node(child_id)
        assert parent_id in child_node.causal_chain
        assert parent_id in self.store.get_parents(child_id)

        # Promote parent: id unchanged, only node_type flips.
        new_parent_id = self.store.promote_to_long_term(parent_id)
        assert new_parent_id == parent_id
        assert self.store.get_node(parent_id).node_type == NodeType.LONG_TERM

        # Child's causal_chain still references the same (now long-term) id.
        child_node = self.store.get_node(child_id)
        assert parent_id in child_node.causal_chain
        assert parent_id in self.store.get_parents(child_id)

    def test_promote_with_multiple_children(self):
        """Promote a node with 3 children — ids unchanged, edges intact."""
        parent_id = self.store.add_node(MemoryNode(summary="parent",
                                                    node_type=NodeType.SHORT_TERM))
        child_ids = []
        for i in range(3):
            cid = self.store.add_node(MemoryNode(summary=f"child-{i}",
                                                  node_type=NodeType.SHORT_TERM))
            self.store.add_edge(parent_id, cid)
            child_ids.append(cid)

        new_parent_id = self.store.promote_to_long_term(parent_id)
        assert new_parent_id == parent_id

        for cid in child_ids:
            child = self.store.get_node(cid)
            assert parent_id in child.causal_chain, \
                f"child {cid}: missing parent {parent_id}"
            assert parent_id in self.store.get_parents(cid)

    def test_promote_long_term_does_nothing(self):
        # Already long-term → promote is a no-op returning None.
        n = MemoryNode(summary="long", node_type=NodeType.LONG_TERM, node_id=5000)
        nid = self.store.add_node(n)
        assert nid == 5000
        assert self.store.promote_to_long_term(nid) is None


class TestSafetyNote:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.store = GraphStore(data_dir=self.tmp)

    def teardown_method(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _add_object(self, obj_id, label, note=""):
        coord = ObjectCoord(obj_id=obj_id, label=label, x=0.0, y=0.0, z=0.0,
                            safety_note=note)
        spatial = SpatialContext(objects=[coord], origin="map")
        return self.store.add_node(MemoryNode(summary=label, spatial_data=spatial))

    def test_set_then_clear(self):
        nid = self._add_object("obj.knife", "knife")
        assert self.store.set_object_safety_note("obj.knife", "blade is sharp") == 1
        assert self.store.get_node(nid).spatial_data.objects[0].safety_note == "blade is sharp"
        # empty note clears it
        assert self.store.set_object_safety_note("obj.knife", "") == 1
        assert self.store.get_node(nid).spatial_data.objects[0].safety_note == ""

    def test_unknown_object_returns_zero(self):
        assert self.store.set_object_safety_note("obj.none", "x") == 0

    def test_same_value_is_noop(self):
        nid = self._add_object("obj.knife", "knife", note="sharp")
        assert self.store.set_object_safety_note("obj.knife", "sharp") == 0
        assert self.store.get_node(nid).spatial_data.objects[0].safety_note == "sharp"

    def test_updates_all_observations_of_object(self):
        nid1 = self._add_object("obj.knife", "knife")
        nid2 = self._add_object("obj.knife", "knife")
        assert self.store.set_object_safety_note("obj.knife", "sharp") == 2
        assert self.store.get_node(nid1).spatial_data.objects[0].safety_note == "sharp"
        assert self.store.get_node(nid2).spatial_data.objects[0].safety_note == "sharp"

    def test_embed_text_includes_safety_note(self):
        nid = self._add_object("obj.knife", "knife", note="blade is sharp")
        text = self.store._scene_embed_text(self.store.get_node(nid))
        assert "blade is sharp" in text

    def test_notes_follow_object_id_across_updates_restart_and_clear(self):
        first = self._add_object("cup-1", "glass")
        other = self._add_object("cup-10", "glass")
        assert self.store.set_object_safety_note("cup-1", "support the base") == 1
        assert self.store.set_object_safety_note("cup-1", "support the base") == 0
        self.store = GraphStore(data_dir=self.tmp)
        new = self._add_object("cup-1", "glass")
        assert self.store.get_node(new).spatial_data.objects[0].safety_note == "support the base"
        assert self.store.get_node(other).spatial_data.objects[0].safety_note == ""
        assert self.store.matching_safety_notes("move glass cup-10") == []
        assert self.store.matching_safety_notes("move glass cup-1") == [
            {"obj_id": "cup-1", "label": "glass", "safety_note": "support the base"}]
        assert self.store.set_object_safety_note("cup-1", "use both hands") == 2
        assert self.store.set_object_safety_note("cup-1", "") == 2
        assert self.store.get_node(first).spatial_data.objects[0].safety_note == ""
        replayed = self._add_object("cup-1", "glass", note="old note")
        assert self.store.get_node(replayed).spatial_data.objects[0].safety_note == ""

    def test_embed_text_without_safety_note(self):
        nid = self._add_object("obj.knife", "knife")
        text = self.store._scene_embed_text(self.store.get_node(nid))
        assert "blade is sharp" not in text


# ── Runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback
    tests = [TestNodeCRUD(), TestNodeListing(), TestEdges(), TestPersistence(),
             TestPromote(), TestSafetyNote()]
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


def test_scene_catalog_pages_latest_observations(tmp_path):
    from memory_service.core.types import LogRecord, ObjectCoord, SpatialContext

    graph = GraphStore(str(tmp_path))
    for key, label, ts, tag in [("b", "cup", 2, "scene"), ("a", "plant", 7, "scene"),
                                ("a", "seed", 2, "scene"), ("c", "desk", 9, "other")]:
        graph.add_node(MemoryNode(raw_log=LogRecord(ts=ts, tag=tag), timestamp=ts,
                                  spatial_data=SpatialContext([ObjectCoord(key, label, x=ts)], origin="map")))
    page = graph.list_mem_objects(limit=1)
    assert (page["total"], page["label_total"], page["next_after"]) == (2, 2, "a")
    assert page["objects"][0]["label"] == "plant" and page["objects"][0]["x"] == 7
    rest = graph.list_mem_objects(after="a")
    assert rest["next_after"] is None and rest["objects"][0]["obj_id"] == "b"
    assert graph.list_mem_objects(label="PLANT")["total"] == 1
    assert graph.scene_object_history("a", "history", 0)["count"] == 2
