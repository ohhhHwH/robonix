"""Graph Store — in-memory dict + MongoDB persistence for MemoryNode.

MongoDB (``scene_nodes`` / ``causal_edges``) is the authoritative store when
available; the JSON file is kept as a graceful-degradation fallback (and a
one-time backfill source).  The same write path updates the Milvus index for nodes
that participate in vector search. Pose-grid records are excluded.

Interface is designed so a NetworkX / Neo4j backend can be swapped in later.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..core.types import CausalRelation, CausalEdge, MemoryNode, NodeType, ObjectCoord, SpatialContext
from .object_timeline import ObjectTimeline
from . import _locked

log = logging.getLogger("scribe_mem")


def _identity_and_grid(obj: ObjectCoord):
    grid = (round(float(obj.x)), round(float(obj.y)))
    return obj.obj_id or (obj.label, grid), grid


class GraphStore:
    """Persistent store for MemoryNode and causal edges.

    The scene hook writes from its own thread while MCP tools write from the
    event loop, so every public method holds one reentrant lock. Unlocked,
    two writers race on the shared graph_store.json.tmp and one os.replace
    finds its file already moved.

    ``mongo`` / ``milvus`` / ``embedder`` are optional backends injected by
    ``service.py``; when absent the store degrades to JSON-only with no
    vector index (``None`` → no-op).
    """

    # Local directory under CWD (matches service MEMORY_DIR default).
    # When run via rbnx boot, CWD = services/memory/ → data at ./memory/
    DEFAULT_DATA_DIR = os.path.join(os.getcwd(), "memory")

    def __init__(self, data_dir: str = "", *, mongo=None, milvus=None, embedder=None,
                 translator=None):
        self._data_dir = Path(data_dir or self.DEFAULT_DATA_DIR)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._nodes: Dict[int, MemoryNode] = {}
        self._scene_timeline: Optional[ObjectTimeline] = None
        # adjacency: node_id -> set of child node_ids
        self._children: Dict[int, Set[int]] = {}
        # reverse: node_id -> set of parent node_ids
        self._parents: Dict[int, Set[int]] = {}
        # Single monotonic counter. node_type is the sole long/short-term
        # discriminator; IDs carry no range semantics (stable across promote).
        self._next_id: int = 0

        self._mongo = mongo
        self._milvus = milvus
        self._embedder = embedder
        self._translator = translator
        self._notes_file = self._data_dir / "safety_notes.json"
        self._notes = json.loads(self._notes_file.read_text(encoding="utf-8")) if self._notes_file.exists() else {}
        self._load()
        if not self._notes_file.exists():
            # Earlier snapshots kept manual notes only on the observation itself.
            notes = {}
            for node in sorted(self._nodes.values(), key=lambda n: n.timestamp):
                for obj in node.spatial_data.objects if node.spatial_data else ():
                    if obj.obj_id and obj.safety_note:
                        labels = sorted({s for s in (obj.label, obj.label_en, obj.label_zh) if s})
                        notes[obj.obj_id] = {"labels": labels, "safety_note": obj.safety_note}
            if notes:
                self._write_notes(notes)
        restored = [n for n in self._nodes.values() if self._inherit_notes(n)]
        if restored:
            self._persist()
            for node in restored:
                self._sync_milvus_upsert(node)

    # ── Node CRUD ──────────────────────────────────────────────────────

    @_locked
    def add_node(self, node: MemoryNode) -> int:
        """Write a node, auto-assigning node_id if not set.

        Returns the assigned node_id.
        """
        if node.node_id <= 0:
            node.node_id = self._next_node_id()
        else:
            # Ensure counter stays ahead of explicit IDs
            self._next_id = max(self._next_id, node.node_id + 1)

        if node.created_at == 0:
            node.created_at = time.time_ns()

        self._inherit_notes(node)
        self._nodes[node.node_id] = node
        if node.node_id not in self._children:
            self._children[node.node_id] = set()
        if node.node_id not in self._parents:
            self._parents[node.node_id] = set()

        self._persist()
        self._sync_milvus_upsert(node)
        return node.node_id

    @_locked
    def get_node(self, node_id: int) -> Optional[MemoryNode]:
        """Get a single node by ID."""
        return self._nodes.get(node_id)

    @_locked
    def get_nodes(self, node_ids: List[int]) -> List[MemoryNode]:
        """Batch query nodes."""
        return [self._nodes[nid] for nid in node_ids if nid in self._nodes]

    @_locked
    def match_scene_shot(
        self, spatial: SpatialContext, timestamp: int, tag: str,
    ) -> list[tuple[ObjectCoord, int, MemoryNode | None]]:
        """Match each object if its most recent observation at capture time was in the same cell."""
        keys = [_identity_and_grid(obj) for obj in spatial.objects]
        wanted = Counter(key for key, _ in keys)
        latest = {}
        at_grid = dict.fromkeys(keys)
        anonymous = Counter()
        for node in self._nodes.values():
            stored = node.spatial_data
            if not stored or stored.origin != spatial.origin:
                continue
            if not node.is_scene and not (node.raw_log and node.raw_log.tag == tag):
                continue
            stamp = node.timestamp
            if stamp > timestamp:
                # A single-object node can contain later shots of the same location.
                times = [*node.frame_ts, node.raw_log.ts if node.raw_log else 0]
                stamp = max((t for t in times if isinstance(t, int) and 0 < t <= timestamp), default=0)
                if not stamp:
                    continue
            rank = (stamp, node.node_id)
            for obj in stored.objects:
                key, grid = _identity_and_grid(obj)
                if key not in wanted:
                    continue
                if not obj.obj_id:
                    anonymous[key] += 1
                latest[key] = max(rank, latest.get(key, rank))
                pair = (key, grid)
                if pair in at_grid:
                    at_grid[pair] = max(rank, at_grid[pair] or rank)

        matches = []
        seen = set()
        for obj, pair in zip(spatial.objects, keys):
            key, _ = pair
            if obj.obj_id and pair in seen:
                continue
            seen.add(pair)
            rank = at_grid[pair]
            identifiable = obj.obj_id or (obj.label and wanted[key] == anonymous[key] == 1)
            if identifiable and rank is not None and rank == latest[key]:
                stamp, node_id = rank
                matches.append((obj, stamp, self._nodes[node_id]))
            else:
                matches.append((obj, 0, None))
        return matches

    def _observations(self):
        if self._scene_timeline is None:
            self._scene_timeline = ObjectTimeline()
            self._scene_timeline.rebuild(node for node in self._nodes.values() if node.is_scene)
        return self._scene_timeline

    @_locked
    def scene_object_history(self, obj_id, op, limit):
        timeline = self._observations()
        if op == "diff":
            return timeline.diff(obj_id)
        history = timeline.history(obj_id, limit=limit)
        return {"obj_id": obj_id, "count": len(history), "history": history}

    @_locked
    def list_mem_objects(self, label: str = "", limit: int = 8, after: str = "") -> dict:
        """Page through each object's latest surviving scene observation."""
        timeline = self._observations()
        latest = {key: timeline.history(key, limit=1)[0] for key in timeline.obj_ids()}
        label = label.strip().casefold()
        matches = sorted(key for key, obj in latest.items() if not label or label in {
            obj[k].casefold() for k in ("label", "label_en", "label_zh") if obj[k]})
        remaining = [key for key in matches if key > after]
        page = remaining[:max(1, min(limit, 20))]
        objects = []
        for key in page:
            obj = latest[key]
            node = self._nodes[obj["node_id"]]
            objects.append(dict(obj, origin=node.spatial_data.origin, has_image_ref=bool(node.image_refs)))
        result = dict(total=len(matches), objects=objects, next_after=page[-1] if len(remaining) > len(page) else None)
        if not label and not after:
            counts = Counter(obj["label"] for obj in latest.values() if obj["label"])
            result.update(label_total=len(counts), label_counts=[
                {"label": name, "count": count}
                for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:32]])
        return result

    @_locked
    def update_node(self, node_id: int, node: MemoryNode) -> None:
        """Update an existing node with optimistic-lock version check.

        Raises ValueError if the node doesn't exist or version mismatch.
        """
        existing = self._nodes.get(node_id)
        if existing is None:
            raise ValueError(f"Node {node_id} not found")
        if node.version != existing.version:
            raise ValueError(
                f"Version conflict for node {node_id}: "
                f"expected {existing.version}, got {node.version}"
            )
        node.version += 1
        self._inherit_notes(node)
        self._nodes[node_id] = node
        self._persist()
        self._sync_milvus_upsert(node)

    @_locked
    def list_by_type(self, node_type: NodeType, limit: int = 100) -> List[MemoryNode]:
        """List nodes by NodeType, sorted by created_at descending."""
        matching = [n for n in self._nodes.values() if n.node_type == node_type]
        matching.sort(key=lambda n: n.created_at, reverse=True)
        return matching[:limit]

    @_locked
    def list_by_time(self, start_ts: int, end_ts: int, limit: int = 100) -> List[MemoryNode]:
        """List nodes within a timestamp range.

        end_ts=0 means no upper bound (up to current time).
        """
        if end_ts == 0:
            end_ts = time.time_ns()
        matching = [n for n in self._nodes.values()
                    if start_ts <= n.timestamp <= end_ts]
        matching.sort(key=lambda n: n.timestamp, reverse=True)
        return matching[:limit]

    @_locked
    def remove_node(self, node_id: int) -> bool:
        """Remove a node and its edges. Returns True if the node existed."""
        if node_id not in self._nodes:
            return False
        # Remove edges
        for child in list(self._children.get(node_id, set())):
            self._parents.get(child, set()).discard(node_id)
        for parent in list(self._parents.get(node_id, set())):
            self._children.get(parent, set()).discard(node_id)
        del self._nodes[node_id]
        self._children.pop(node_id, None)
        self._parents.pop(node_id, None)
        if self._mongo is not None:
            self._mongo.delete_node(node_id)
            self._mongo.delete_edges_for(node_id)
        self._persist()
        self._sync_milvus_delete(node_id)
        return True

    @_locked
    def clear_all(self) -> None:
        """Remove all nodes, edges, and reset the ID counter."""
        self._notes_file.unlink(missing_ok=True)
        self._notes.clear()
        self._nodes.clear()
        self._children.clear()
        self._parents.clear()
        self._next_id = 0
        if self._mongo is not None:
            self._mongo.clear_scene()
            self._mongo.clear_edges()
        if self._milvus is not None:
            self._milvus.clear_kind("scene")
        self._persist()

    @_locked
    def count(self) -> int:
        """Total number of nodes."""
        return len(self._nodes)

    @_locked
    def all_ids(self) -> List[int]:
        """Return all node IDs."""
        return list(self._nodes.keys())

    # ── Causal edges ───────────────────────────────────────────────────

    @_locked
    def add_edge(self, parent_id: int, child_id: int) -> None:
        """Add a causal edge: parent → child."""
        if parent_id not in self._nodes or child_id not in self._nodes:
            raise ValueError(f"Edge endpoint not found: {parent_id} -> {child_id}")

        self._children.setdefault(parent_id, set()).add(child_id)
        self._parents.setdefault(child_id, set()).add(parent_id)

        # Update causal_chain on child node
        child_node = self._nodes[child_id]
        if parent_id not in child_node.causal_chain:
            child_node.causal_chain = list(child_node.causal_chain) + [parent_id]

        self._persist()

    @_locked
    def get_parents(self, node_id: int) -> List[int]:
        """Return parent node IDs for a given node."""
        return sorted(self._parents.get(node_id, set()))

    @_locked
    def get_children(self, node_id: int) -> List[int]:
        """Return child node IDs for a given node."""
        return sorted(self._children.get(node_id, set()))

    @_locked
    def get_all_edges(self) -> List[CausalEdge]:
        """Return all causal edges in the graph."""
        edges: List[CausalEdge] = []
        for parent_id, children in self._children.items():
            for child_id in children:
                edges.append(CausalEdge(
                    from_node_id=parent_id,
                    to_node_id=child_id,
                    relation=CausalRelation.ENABLES,
                ))
        return edges

    # ── Internal ───────────────────────────────────────────────────────

    def _next_node_id(self) -> int:
        """Auto-increment monotonic ID (no long/short range semantics)."""
        nid = self._next_id
        self._next_id += 1
        return nid

    @_locked
    def promote_to_long_term(self, node_id: int) -> Optional[int]:
        """Mark a short-term node long-term, keeping its stable ``node_id``.

        Returns the node_id, or None if not found / already long-term.
        ``node_type`` is the sole long/short discriminator now, so promote
        does not renumber — it flips the flag and re-syncs Milvus so the
        ``node_type`` scalar filter stops missing the freshly-promoted node.
        """
        node = self._nodes.get(node_id)
        if node is None or node.node_type == NodeType.LONG_TERM:
            return None

        node.node_type = NodeType.LONG_TERM
        node.version += 1
        self._persist()
        self._sync_milvus_upsert(node)
        return node_id

    @_locked
    def set_object_safety_note(self, obj_id: str, safety_note: str) -> int:
        """Set (or clear, when empty) the safety note on an object.

        ``safety_note`` is a stable property of the object key
        (``ObjectCoord.obj_id``), so every observation node that carries that
        object gets the same note.  Returns the number of nodes updated.
        The cached vector is invalidated and re-synced because the safety note
        is part of ``_scene_embed_text``.
        """
        note = (safety_note or "").strip()
        objects = [obj for node in self._nodes.values() if node.spatial_data
                   for obj in node.spatial_data.objects if obj.obj_id == obj_id]
        previous = self._notes.get(obj_id)
        if not objects and previous is None:
            return 0
        labels = {label for obj in objects for label in (obj.label, obj.label_en, obj.label_zh) if label}
        annotation = {"labels": sorted(labels.union((previous or {}).get("labels", []))),
                      "safety_note": note}
        if previous != annotation:
            self._write_notes({**self._notes, obj_id: annotation})
        changed = [n for n in self._nodes.values() if self._inherit_notes(n)]
        if not changed:
            return 0
        self._persist()
        for node in changed:
            self._sync_milvus_upsert(node)
        return len(changed)

    def _write_notes(self, notes):
        tmp = self._notes_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._notes_file)
        self._notes = notes

    def _inherit_notes(self, node: MemoryNode) -> bool:
        changed = False
        for obj in node.spatial_data.objects if node.spatial_data else ():
            annotation = self._notes.get(obj.obj_id)
            if annotation is not None and obj.safety_note != annotation["safety_note"]:
                obj.safety_note = annotation["safety_note"]
                node.embedding = []
                changed = True
        return changed

    @_locked
    def matching_safety_notes(self, query, hits=()):
        """Prefer explicit object names, including annotations from a previous boot."""
        words = query.casefold()
        known_ids = set(self._notes)
        known_ids.update(o.obj_id for n in self._nodes.values() if n.spatial_data
                         for o in n.spatial_data.objects if o.obj_id)
        explicit_ids = {i for i in known_ids if i.casefold() in words and
                        re.search(r"(?<![a-z0-9_-])" + re.escape(i.casefold()) + r"(?![a-z0-9_-])", words)}
        matches = []
        for obj_id, annotation in self._notes.items():
            labels = annotation["labels"]
            match = obj_id in explicit_ids if explicit_ids else any(s.casefold() in words for s in labels)
            if annotation["safety_note"] and match:
                matches.append({"obj_id": obj_id, "label": " / ".join(labels),
                                "safety_note": annotation["safety_note"]})
        if matches or not hits:
            return matches
        # A semantic match may be in another language. Keep the owning object
        # with each note so the planner can disambiguate the top observation.
        candidates = {}
        for hit in hits if explicit_ids else hits[:1]:
            objects = ((hit.get("scene") or {}).get("spatial_data") or {}).get("objects", [])
            for obj in objects:
                if obj.get("safety_note") and (not explicit_ids or obj["obj_id"] in explicit_ids):
                    candidates[obj["obj_id"]] = {k: obj[k] for k in ("obj_id", "label", "safety_note")}
        return list(candidates.values())

    def _scene_embed_text(self, node: MemoryNode) -> str:
        """Chinese embed text for a scene node (design doc 补充：双路径 embedding).

        The VLM writes ``summary_en``; translate it to Chinese so the scene
        vector matches the Chinese queries it is ranked against. Degrades to
        English when the translator is absent or not loaded.

        Object safety notes (``ObjectCoord.safety_note``) are folded into the
        source text so safety descriptions are searchable by the vector route.
        """
        text = (node.summary_en or node.summary or "").strip()
        if node.spatial_data is not None:
            notes = [o.safety_note for o in node.spatial_data.objects
                     if o.safety_note]
            if notes:
                text = f"{text} {' '.join(notes)}".strip()
        if self._translator is not None and text:
            return self._translator.translate(text).strip() or text
        return text

    def _milvus_vector(self, node: MemoryNode) -> List[float]:
        """Return the cached vector, computing + caching it when empty."""
        if node.embedding:
            return list(node.embedding)
        if self._embedder is None:
            return []
        try:
            vec = self._embedder.encode(self._scene_embed_text(node))
            node.embedding = vec
            return vec
        except Exception as e:  # noqa: BLE001 — vector index is best-effort
            log.warning("graph_store: embed for node %d failed: %s", node.node_id, e)
            return []

    def _sync_milvus_upsert(self, node: MemoryNode) -> bool:
        if node.is_pose_grid or self._milvus is None or not self._milvus.available:
            return False
        vec = self._milvus_vector(node)
        if not vec:
            return False
        self._milvus.upsert(
            str(node.node_id),
            vec,
            kind="scene",
            node_type=node.node_type.value,
            timestamp=node.timestamp,
        )
        return True

    def _sync_milvus_delete(self, node_id: int) -> None:
        if self._milvus is not None and self._milvus.available:
            self._milvus.delete(str(node_id))

    @_locked
    def rebuild_milvus(self) -> int:
        """Return the number of node vectors submitted to Milvus."""
        if self._milvus is None or not self._milvus.available:
            return 0
        return sum(self._sync_milvus_upsert(node) for node in self._nodes.values())

    def _persist(self) -> None:
        """Flush nodes and edges to the JSON fallback + MongoDB."""
        self._scene_timeline = None
        nodes_data = []
        for n in self._nodes.values():
            d = n.to_dict()
            d.pop("embedding", None)  # vector is derived → lives only in Milvus
            nodes_data.append(d)
        edges_data = []
        for parent_id, children in self._children.items():
            for child_id in children:
                edges_data.append({"from": parent_id, "to": child_id})

        payload = {
            "next_id": self._next_id,
            "nodes": nodes_data,
            "edges": edges_data,
        }
        filepath = self._data_dir / "graph_store.json"
        tmp = str(filepath) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, str(filepath))

        # Mongo (authoritative) — only metadata, never embedding/images.
        if self._mongo is not None and self._mongo.available:
            for node in self._nodes.values():
                self._mongo.upsert_node(node)
            self._mongo.upsert_edges(self.get_all_edges())

    def _load(self) -> None:
        """Restore from JSON first, then overlay / backfill MongoDB."""
        filepath = self._data_dir / "graph_store.json"
        if filepath.exists():
            with open(filepath) as f:
                data = json.load(f)

            # Back-compat: legacy JSON carried next_short_id / next_long_id.
            self._next_id = data.get(
                "next_id",
                max(data.get("next_short_id", 0), data.get("next_long_id", 1000)),
            )

            for nd in data.get("nodes", []):
                node = MemoryNode.from_dict(nd)
                self._nodes[node.node_id] = node
                self._children[node.node_id] = set()
                self._parents[node.node_id] = set()

            for ed in data.get("edges", []):
                pid, cid = ed["from"], ed["to"]
                self._children.setdefault(pid, set()).add(cid)
                self._parents.setdefault(cid, set()).add(pid)

        if self._mongo is not None and self._mongo.available:
            mongo_nodes = self._mongo.all_nodes()
            if mongo_nodes:
                # Mongo is authoritative — replace the JSON view.
                self._nodes = {n.node_id: n for n in mongo_nodes}
                self._children = {nid: set() for nid in self._nodes}
                self._parents = {nid: set() for nid in self._nodes}
                for e in self._mongo.all_edges():
                    self._children.setdefault(e.from_node_id, set()).add(e.to_node_id)
                    self._parents.setdefault(e.to_node_id, set()).add(e.from_node_id)
            else:
                # One-time backfill: JSON history → Mongo.
                for node in self._nodes.values():
                    self._mongo.upsert_node(node)
                self._mongo.upsert_edges(self.get_all_edges())

        if self._nodes:
            self._next_id = max(self._next_id, max(self._nodes) + 1)
            grids = [n for n in self._nodes.values() if n.is_pose_grid]
            for node in grids:
                node.embedding = []
            if grids and self._milvus is not None:
                self._milvus.discard_pose_grid_vectors([n.node_id for n in grids])
            self._backfill_summary_zh()

    def _backfill_summary_zh(self) -> None:
        """Translate ``summary_zh`` that never went through the translator.

        Nodes written before the translator was fixed stored ``summary_zh``
        equal to the untranslated ``summary_en`` (the no-op fallback).  Re-run
        the translation so the field holds Chinese.  Idempotent: a node whose
        ``summary_zh`` already differs from ``summary_en`` is left alone, and
        CJK sources pass through the translator unchanged, so real work is
        paid only once per node.

        Pose-grid summaries keep their stored values. Other place and path
        records use the source descriptor.
        """
        if self._translator is None:
            return
        changed = False
        for node in self._nodes.values():
            if node.is_pose_grid:
                continue
            src = (node.summary_en or node.summary or "").strip()
            if not src:
                continue
            nt = node.node_type.value if node.node_type else ""
            if nt in (NodeType.PLACE.value, NodeType.PATH_SEGMENT.value):
                if node.summary_zh != src:
                    node.summary_zh = src
                    changed = True
                continue
            # Re-translate when still untranslated (== source) or when an
            # earlier translator left a <unk> glyph. sentencepiece renders
            # <unk> as U+2047 "⁇"; some tokenizers use U+FFFD instead.
            if (node.summary_zh and node.summary_zh != src
                    and "⁇" not in node.summary_zh
                    and "�" not in node.summary_zh):
                continue
            zh = self._translator.translate(src).strip()
            if zh and zh != node.summary_zh:
                node.summary_zh = zh
                changed = True
        if changed:
            self._persist()
