"""Tests for core.fusion — RRF + weighted linear fusion + router dispatch."""

import asyncio
import sys, os
from unittest.mock import Mock
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory_service.core.fusion import (
    reciprocal_rank_fusion, rank_from_scores, weighted_linear_fusion, fuse,
    FusedSearch, mark_ambiguous, RRF_K,
)
from memory_service.core.types import MemoryNode, NodeType, TagSet
from memory_service.storage.graph_store import GraphStore
from memory_service.storage.tag_index import TagIndex
from memory_service.storage.vector_store import VectorStore


def test_fused_hits_only_count_returned_nodes_once(tmp_path):
    graph = GraphStore(str(tmp_path))
    tags, vectors = TagIndex(), VectorStore(embedding_enabled=False)
    for label in ("cup", "plate"):
        node = MemoryNode(summary=f"red {label}", tags=TagSet(objects_present=[label]),
                          node_type=NodeType.OBJECT_OBSERVATION)
        graph.add_node(node)
        tags.insert(node.node_id, node.tags)
        vectors.insert(node.node_id, [], node.summary)
    search = FusedSearch(graph=graph, tags=tags, vectors=vectors)
    options = dict(top_k=1, routes=["keyword", "tag"])
    asyncio.run(search.search("red cup", record_access=False, **options))
    assert all(n.access_count == 0 for n in graph.get_nodes(graph.all_ids()))
    result = asyncio.run(search.search("red cup", **options))["results"]
    assert len(result) == 1 and set(result[0]["route_scores"]) == {"keyword", "tag"}
    cup, plate = GraphStore(str(tmp_path)).get_nodes(graph.all_ids())
    assert cup.summary == "red cup" and cup.access_count == 1 and cup.last_access > 0
    assert plate.access_count == 0 and plate.last_access == 0


def test_deleted_hits_never_occupy_a_result_slot(tmp_path, monkeypatch):
    graph = GraphStore(str(tmp_path))
    nid = graph.add_node(MemoryNode(summary="cup", node_type=NodeType.OBJECT_OBSERVATION))
    monkeypatch.setattr(graph, "pending_deletions", lambda: [123])
    milvus = Mock()
    milvus.search.return_value = [{"doc_id": "456", "score": .9}, {"doc_id": str(nid), "score": .8}]
    search = FusedSearch(graph=graph, milvus=milvus, bge=Mock(encode=Mock(return_value=[1.])))
    options = dict(top_k=1, routes=["vector"], domain="scene")
    result = asyncio.run(search.search("cup", **options))["results"]
    assert milvus.search.call_args.kwargs["exclude_scene_ids"] == [123]
    assert [r["doc_id"] for r in result] == [str(nid)]

    record = graph.record_access

    def delete_before_counting(ids):
        graph.remove_node(nid)
        return record(ids)

    monkeypatch.setattr(graph, "record_access", delete_before_counting)
    assert asyncio.run(search.search("cup", **options))["results"] == []


class TestReciprocalRankFusion:
    def test_basic_rrf_aggregates_ranks(self):
        rankings = {"vector": ["a", "b"], "keyword": ["b", "a"]}
        fused = dict(reciprocal_rank_fusion(rankings))
        # a: 1/(60+1) + 1/(60+2); b: 1/(60+2) + 1/(60+1) → equal
        assert abs(fused["a"] - fused["b"]) < 1e-9
        assert set(fused) == {"a", "b"}

    def test_higher_rank_means_higher_score(self):
        fused = dict(reciprocal_rank_fusion({"r": ["top", "mid", "low"]}))
        assert fused["top"] > fused["mid"] > fused["low"]

    def test_doc_absent_from_route_contributes_nothing(self):
        rankings = {"a": ["x"], "b": ["y", "x"]}
        fused = dict(reciprocal_rank_fusion(rankings))
        # x appears in both routes, y only in b → x outranks y
        assert fused["x"] > fused["y"]

    def test_weights_scale_route_votes(self):
        rankings = {"a": ["x"], "b": ["x", "y"]}
        base = dict(reciprocal_rank_fusion(rankings))["x"]
        zero_b = dict(reciprocal_rank_fusion(rankings, weights={"b": 0.0}))["x"]
        # only route a contributes when b's weight is zero
        assert abs(zero_b - (1.0 / (RRF_K + 1))) < 1e-9
        assert zero_b < base

    def test_route_missing_weight_defaults_to_one(self):
        rankings = {"a": ["x"], "b": ["x"]}
        fused = dict(reciprocal_rank_fusion(rankings, weights={"a": 2.0}))
        # a: 2/61, b: 1/61 → total 3/61
        assert abs(fused["x"] - (3.0 / (RRF_K + 1))) < 1e-9

    def test_empty_rankings(self):
        assert reciprocal_rank_fusion({}) == []

    def test_sorted_descending(self):
        rankings = {"a": ["x", "y"], "b": ["x", "z"]}
        fused = reciprocal_rank_fusion(rankings)
        scores = [s for _, s in fused]
        assert scores == sorted(scores, reverse=True)


class TestLinearFusion:
    def test_minmax_normalize_and_sum(self):
        score_maps = {"a": {"x": 1.0, "y": 0.0}, "b": {"x": 5.0, "y": 10.0}}
        fused = dict(weighted_linear_fusion(score_maps))
        # a: x=1, y=0; b: x=0, y=1 → x=1.0, y=1.0 (tie)
        assert abs(fused["x"] - fused["y"]) < 1e-9

    def test_single_element_route_normalizes_to_zero(self):
        fused = dict(weighted_linear_fusion({"a": {"only": 42.0}}))
        assert fused["only"] == 0.0

    def test_empty_score_maps(self):
        assert weighted_linear_fusion({}) == []


class TestFuseDispatch:
    def test_rrf_default(self):
        out = fuse(rankings={"r": ["x", "y"]})
        assert out[0][0] == "x"

    def test_linear_dispatch(self):
        out = fuse(score_maps={"r": {"x": 1.0, "y": 0.0}}, fusion="linear")
        assert out[0][0] == "x"


class TestRankFromScores:
    def test_strips_scores(self):
        assert rank_from_scores([("a", 0.9), ("b", 0.5)]) == ["a", "b"]


class TestMarkAmbiguous:
    @staticmethod
    def _rs(*sims):
        return [{"similarity": s} for s in sims]

    def test_tight_scores_all_ambiguous(self):
        rs = mark_ambiguous(self._rs(0.80, 0.79, 0.78), 0.05)
        assert [r["ambiguous"] for r in rs] == [True, True, True]

    def test_clear_gap_only_top(self):
        rs = mark_ambiguous(self._rs(0.90, 0.70, 0.69), 0.05)
        assert [r["ambiguous"] for r in rs] == [True, False, False]

    def test_partial_prefix(self):
        rs = mark_ambiguous(self._rs(0.80, 0.78, 0.76, 0.70), 0.05)
        assert [r["ambiguous"] for r in rs] == [True, True, True, False]

    def test_none_similarity_never_ambiguous(self):
        rs = mark_ambiguous([{"similarity": None}, {"similarity": 0.9}], 0.05)
        assert rs[0]["ambiguous"] is False
        assert rs[1]["ambiguous"] is True

    def test_all_none_no_ambiguous(self):
        rs = mark_ambiguous([{"similarity": None}, {"similarity": None}], 0.05)
        assert [r["ambiguous"] for r in rs] == [False, False]

    def test_gap_zero_only_exact_best(self):
        rs = mark_ambiguous(self._rs(0.9, 0.9, 0.8), 0.0)
        assert [r["ambiguous"] for r in rs] == [True, True, False]


# ── Runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import traceback
    tests = [TestReciprocalRankFusion(), TestLinearFusion(),
             TestFuseDispatch(), TestRankFromScores(), TestMarkAmbiguous()]
    passed = failed = 0
    for obj in tests:
        cls_name = type(obj).__name__
        for name in dir(obj):
            if name.startswith("test_"):
                try:
                    getattr(obj, name)()
                    print(f"  PASS {cls_name}.{name}")
                    passed += 1
                except Exception:
                    print(f"  FAIL {cls_name}.{name}")
                    traceback.print_exc()
                    failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
