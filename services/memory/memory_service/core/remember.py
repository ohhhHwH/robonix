"""Remember pipeline — transform LogRecord → MemoryNode and persist.

Pipeline:
  1. Extract tags from LogRecord + SpatialContext (rule-based for Phase1)
  2. Generate one-line summary (template-based for Phase1)
  3. Build MemoryNode
  4. graph_store.add_node(node)            — assign node_id + persist
  5. If image_base64 → ImageStore.save → update image_refs + persist
  6. tag_index.insert(node_id, tags)        — inverted index
  7. vector_store.insert(node_id, emb, summary) — vector + BM25
  8. If parent_node_id → add causal edge + persist
  9. Return RememberResponse
"""

from __future__ import annotations

import base64
import json
import logging
import time
from dataclasses import replace
from typing import List, Optional

from ..constants import SHOT_MIN_INTERVAL_NS
from ..storage.graph_store import GraphStore
from ..storage.tag_index import TagIndex
from ..storage.vector_store import VectorStore
from .types import (
    LogRecord, MemoryNode, NodeType, SpatialContext, TagSet,
    RememberRequest, RememberResponse,
)

log = logging.getLogger("scribe_mem")

# ── Keyword sets for rule-based tag extraction (Phase1) ─────────────────

_SCENE_KEYWORDS = {
    "kitchen": ["kitchen", "sink", "stove", "fridge", "counter", "oven"],
    "living_room": ["living room", "sofa", "couch", "television", "coffee table"],
    "workshop": ["workshop", "workbench", "crafting table", "table saw", "tool rack"],
    "bedroom": ["bedroom", "bed", "wardrobe", "closet", "pillow"],
    "outdoor": ["outdoor", "garden", "yard", "street", "park", "outside"],
}

_ACTION_KEYWORDS = {
    "grasp": ["grasp", "grab", "pick", "hold", "take", "collect"],
    "place": ["place", "put", "set", "drop", "release", "leave"],
    "navigate": ["navigate", "move", "go", "walk", "drive", "travel", "approach"],
    "craft": ["craft", "make", "build", "create", "assemble", "combine"],
    "observe": ["observe", "see", "look", "watch", "scan", "inspect", "detect"],
}

_TASK_KEYWORDS = {
    "fetch": ["fetch", "get", "bring", "retrieve", "deliver"],
    "build": ["build", "construct", "assemble", "craft", "make", "create"],
    "explore": ["explore", "scan", "survey", "map", "search", "find"],
    "dialogue": ["ask", "tell", "say", "answer", "inform", "report"],
}


def _rule_based_tag_extraction(log_record: LogRecord,
                                spatial: Optional[SpatialContext],
                                kv: Optional[dict] = None) -> TagSet:
    """Extract TagSet using keyword matching on LogRecord.msg.

    Phase1 rule-based extraction. Phase2: upgrade to LLM-based extraction.

    When ``kv`` carries ``task_type`` (set by Pilot for plan-save calls),
    tag extraction skips keyword matching and uses the explicit fields.
    """
    kv = kv or {}
    msg_lower = log_record.msg.lower()
    tags = TagSet()

    # ── Explicit task_type from kv (Pilot plan-save path) ──
    explicit_task = kv.get("task_type", "")
    if explicit_task == "plan":
        tags.task_type = "plan"
        tags.success = kv.get("success", "true") in ("true", "True", True, 1)
        tags.action_type = "plan"
        tags.difficulty = kv.get("difficulty", "medium")
        # scene_type if provided via kv
        if kv.get("scene_type"):
            tags.scene_type = kv.get("scene_type", "")
        # tool source
        if log_record.tag:
            tags.tool_used = [log_record.tag]
        return tags

    # ── Scene type ──
    for scene, keywords in _SCENE_KEYWORDS.items():
        for kw in keywords:
            if kw in msg_lower:
                tags.scene_type = scene
                break
        if tags.scene_type:
            break

    # ── Action type ──
    for action, keywords in _ACTION_KEYWORDS.items():
        for kw in keywords:
            if kw in msg_lower:
                tags.action_type = action
                break
        if tags.action_type:
            break

    # ── Task type ──
    for task, keywords in _TASK_KEYWORDS.items():
        for kw in keywords:
            if kw in msg_lower:
                tags.task_type = task
                break
        if tags.task_type:
            break

    # Default: observations with no matched task_type → "observe".
    # Plan nodes skip this path entirely (kv.task_type="plan" early return).
    if not tags.task_type:
        tags.task_type = "observe"

    # ── Success ──
    tags.success = (log_record.level.lower() not in ("error", "warn"))

    # ── Objects from spatial context ──
    if spatial:
        for obj in spatial.objects:
            if obj.label and obj.label not in tags.objects_present:
                tags.objects_present.append(obj.label)

    # ── Difficulty (heuristic: message length + action complexity) ──
    msg_len = len(log_record.msg)
    if msg_len > 200:
        tags.difficulty = "hard"
    elif msg_len > 80:
        tags.difficulty = "medium"
    else:
        tags.difficulty = "easy"

    # ── Tool / source ──
    if log_record.tag:
        tags.tool_used = [log_record.tag]

    # ── Region from kv (scene passes room name via kv.region) ──
    region = kv.get("region", "")
    if region:
        tags.region = str(region)
        # Also set scene_type from region if not already set by keyword match
        if not tags.scene_type:
            tags.scene_type = str(region)

    return tags


def _generate_summary(log_record: LogRecord,
                       spatial: Optional[SpatialContext],
                       kv: Optional[dict] = None) -> str:
    """Template-based summary generation. Phase2: upgrade to LLM.

    Format: "{label} in {area}" — or just "{label}" when the area is unknown.
    Dropping the action/outcome template keeps the object label dominant so
    embeddings and keyword search can actually distinguish objects.

    For plan-type memories, the summary is derived from ``kv.plan_query``
    and ``kv.plan_description`` so it reads as a reusable reference plan.
    """
    kv = kv or {}

    # ── Plan-type summary ──
    if kv.get("task_type") == "plan":
        plan_query = kv.get("plan_query", log_record.msg)
        plan_desc = kv.get("plan_description", "")
        n_steps = len(kv.get("plan_steps", "").split("\n")) if kv.get("plan_steps") else 0
        parts = [f"successful plan: \"{plan_query}\""]
        if plan_desc:
            parts.append(f"({plan_desc})")
        if n_steps:
            parts.append(f"[{n_steps} steps]")
        return " ".join(parts)

    msg_lower = log_record.msg.lower()

    # Determine scene — keyword match first, then fall back to region from
    # annotations (kv.region is set by scene's ObjectWatchdog via point_in_polygon
    # lookup against SCENE_ANNOTATIONS_DIR/<map_id>.json room polygons).
    scene = "unknown area"
    for s, keywords in _SCENE_KEYWORDS.items():
        for kw in keywords:
            if kw in msg_lower:
                scene = s.replace("_", " ")
                break
        if scene != "unknown area":
            break
    if scene == "unknown area":
        region = kv.get("region", "")
        if region:
            scene = str(region)

    # Objects — the summary is just the object label(s); the fixed
    # action/outcome/area template is what diluted embeddings before, so it
    # is gone. Area is only appended when actually known (not "unknown area").
    obj_names: List[str] = []
    if spatial:
        obj_names = [o.label for o in spatial.objects if o.label]
    obj_str = ", ".join(obj_names) if obj_names else ""

    if not obj_str:
        return scene
    if scene == "unknown area":
        return obj_str
    return f"{obj_str} in {scene}"


def _kv_json_load(raw, default):
    """Parse a kv field that may be a JSON string or a native value.

    Returns *default* when raw is empty or unparseable, so malformed
    dataset fields degrade to an empty collection instead of raising.
    """
    if raw is None or raw == "":
        return default
    if not isinstance(raw, str):
        return raw  # already a native list/dict
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


# ── Pipeline ────────────────────────────────────────────────────────────

class RememberPipeline:
    """Orchestrate the remember (write) path across all storage layers.

    If an ``ImageStore`` is provided and the request ``kv`` contains
    ``image_base64``, the pipeline saves the decoded image to
    ``data/images/{node_id}/`` and populates ``MemoryNode.image_refs``.
    """

    def __init__(self, graph_store: GraphStore, tag_index: TagIndex,
                 vector_store: VectorStore,
                 image_store: "ImageStore | None" = None,
                 object_timeline=None,
                 translator=None):
        self._graph = graph_store
        self._tags = tag_index
        self._vectors = vector_store
        self._images = image_store
        # Optional cross-time object index (design §2) — recording is a no-op
        # when absent so standalone/test constructions stay unchanged.
        self._object_timeline = object_timeline
        # Optional EN→ZH translator for summary_zh; absent in tests/standalone.
        self._translator = translator

    def append_scene_image(self, node: MemoryNode, image_base64: str, timestamp: int) -> None:
        node = replace(node, timestamp=timestamp)
        if image_base64 and self._images is not None:
            self._images.save(node.node_id, base64.b64decode(image_base64))
            node.image_refs = self._images.list(node.node_id)
            node.frame_ts = [*node.frame_ts, timestamp]
        self._graph.update_node(node.node_id, node)

    async def save_scene_shot(self, request: RememberRequest) -> RememberResponse:
        spatial = request.spatial
        if spatial is None or not spatial.objects:
            return await self.execute(request)

        timestamp = request.log_record.ts or time.time_ns()
        matches = self._graph.match_scene_shot(spatial, timestamp, request.log_record.tag)
        pending = [obj for obj, last_shot, node in matches
                   if node is None or timestamp - last_shot > SHOT_MIN_INTERVAL_NS]
        if not pending:
            _, node_id = max((last_shot, node.node_id) for _, last_shot, node in matches)
            log.info("scene_hook.dedup: node %d within shot gate — skipping", node_id)
            return RememberResponse(node_id=node_id)

        # Appending to a shared node would also refresh the other objects' timestamps.
        if len(matches) == 1:
            _, _, node = matches[0]
            if node is not None and len(node.spatial_data.objects) == 1 and timestamp > node.timestamp:
                self.append_scene_image(node, request.image_base64 or request.kv.get("image_base64", ""), timestamp)
                return RememberResponse(node_id=node.node_id)

        return await self.execute(replace(request, spatial=replace(spatial, objects=pending)))

    async def execute(self, request: RememberRequest) -> RememberResponse:
        """Execute the remember pipeline.

        Returns:
            RememberResponse with the new node_id.
        """
        log_record = request.log_record
        spatial = request.spatial
        kv = request.kv or {}

        # ── Plan shortcut: plan nodes live only in ptdl_store ──
        # Plans are NOT stored in the CKG (graph_store / tag_index /
        # vector_store).  They go exclusively to the standalone
        # ptdl_store.json so plan history is independent of the
        # per-session graph lifecycle (clean_start, compact, forget).
        if kv.get("task_type") == "plan":
            try:
                from ..storage.ptdl_store import get_ptdl_store
                ptdl = get_ptdl_store()
                steps_list = [
                    s.strip()
                    for s in kv.get("plan_steps", "").split("\n")
                    if s.strip()
                ]
                plan_count = int(kv.get("plan_count", "1"))
                canceled_count = int(kv.get("canceled_count", "0"))
                ptdl.add(
                    query=kv.get("plan_query", log_record.msg),
                    description=kv.get("plan_description", ""),
                    steps=steps_list,
                    plan_count=plan_count,
                    canceled_count=canceled_count,
                )
                plan_query = kv.get("plan_query", log_record.msg)
                log.info("remember: plan → ptdl_store only: \"%s\" (%d steps)",
                         plan_query, len(steps_list))
                return RememberResponse(
                    node_id=-1,
                    message=f"Plan saved to ptdl_store: \"{plan_query}\"",
                )
            except Exception as e:
                log.warning("remember: ptdl_store save failed: %s", e)
                return RememberResponse(
                    node_id=-1,
                    message=f"Plan save failed: {e}",
                )

        # 1. Extract tags
        tags = _rule_based_tag_extraction(log_record, spatial, kv)

        # 2. Generate summary — for path_segment/object_observation/place/plan,
        # use the caller-provided message directly (contains structured info).
        if kv.get("node_type") in ("path_segment", "object_observation", "place", "plan"):
            summary = log_record.msg
        else:
            summary = _generate_summary(log_record, spatial, kv)

        # 3. Build MemoryNode (without node_id — GraphStore assigns it)
        now = time.time_ns()
        if kv.get("task_type") == "plan":
            # unreachable — handled by early return above
            raise AssertionError("plan should not reach here")
        elif kv.get("node_type") == "path_segment":
            embedding_text = summary
            node_type = NodeType.PATH_SEGMENT
            weight = 0.6
        elif kv.get("node_type") == "object_observation":
            embedding_text = summary
            node_type = NodeType.OBJECT_OBSERVATION
            weight = 0.5
        elif kv.get("node_type") == "place":
            embedding_text = summary
            node_type = NodeType.PLACE
            weight = 0.7  # place nodes are important spatial anchors
        elif kv.get("node_type") == "plan":
            embedding_text = summary
            node_type = NodeType.LONG_TERM  # plan as long-term (reusable)
            weight = 0.8  # plans are high-value reference points
        else:
            embedding_text = summary
            node_type = NodeType.SHORT_TERM
            weight = 0.5

        embedding = self._vectors.encode(embedding_text, modality="text")

        # ── Dataset-spec media refs (P0) from kv JSON strings ──
        depth_refs = _kv_json_load(kv.get("depth_refs"), [])
        frame_ts = _kv_json_load(kv.get("frame_ts"), [])
        video_clip_refs = _kv_json_load(kv.get("video_clip_refs"), [])
        confidence_flags = _kv_json_load(kv.get("confidence_flags"), {})

        node = MemoryNode(
            node_id=0,  # GraphStore will assign
            summary=summary,
            summary_zh=(self._translator.translate(summary)
                        if self._translator is not None else summary),
            summary_en=summary,
            raw_log=log_record,
            timestamp=log_record.ts or now,
            spatial_data=spatial,
            time_range=request.time_range,
            camera_params=request.camera_params,
            tags=tags,
            weight=weight,
            embedding=embedding,
            node_type=node_type,
            created_at=now,
            version=1,
            depth_refs=depth_refs,
            frame_ts=frame_ts,
            video_clip_refs=video_clip_refs,
            confidence_flags=confidence_flags,
        )

        # 4. Persist to GraphStore first to get node_id
        node_id = self._graph.add_node(node)
        node.node_id = node_id

        # 4b. Depth frame (P0: received but NOT persisted — depth binary
        # persistence is P1 to avoid coupling with ImageStore changes).
        if request.depth_base64:
            log.info("remember: node %d depth_base64 received (%d chars) — "
                     "not persisted (P0)", node_id, len(request.depth_base64))

        # 5. Save image if provided (top-level image_base64 or kv fallback)
        img_b64 = request.image_base64 or request.kv.get("image_base64", "")
        if self._images and img_b64:
            t_img = time.time()
            b64_len = len(img_b64)
            log.info("remember: decoding base64 image (%d chars) for node %d",
                     b64_len, node_id)
            try:
                img_bytes = base64.b64decode(img_b64)
                saved_path = self._images.save(node_id, img_bytes)
                node.image_refs = self._images.list(node_id)
                # Persist image_refs to JSON — add_node() already wrote
                # a snapshot without them.  update_node() bumps the
                # version and flushes; the node object is the same
                # reference so the in-memory state is already correct.
                self._graph.update_node(node_id, node)
                img_ms = (time.time() - t_img) * 1000
                log.info("remember: node %d → saved image %s (%.1f KB, %dms)",
                         node_id, saved_path, len(img_bytes) / 1024, round(img_ms))
            except Exception as e:
                img_ms = (time.time() - t_img) * 1000
                log.warning("remember: node %d image save FAILED after %dms: %s: %s",
                           node_id, round(img_ms), type(e).__name__, e)

        # 6. Tags first into inverted index (plus stable obj_id keys — design §2)
        obj_ids = [o.obj_id for o in (spatial.objects if spatial else []) if o.obj_id]
        self._tags.insert(node_id, tags, obj_ids=obj_ids)

        # 6b. Record the object timeline (design §2) — one snapshot per object.
        if self._object_timeline is not None and spatial is not None:
            for coord in spatial.objects:
                if coord.obj_id:
                    self._object_timeline.record(
                        coord.obj_id, node_id, coord, node.timestamp,
                    )

        # 7. Vector + BM25 index
        self._vectors.insert(node_id, embedding, summary)

        # 8. Causal edges — explicit parent + auto-linker
        if request.parent_node_id is not None:
            try:
                self._graph.add_edge(request.parent_node_id, node_id)
            except ValueError:
                log.warning("remember: parent_node_id %d not found, skipping edge",
                           request.parent_node_id)
        # Auto-link: session pipeline, plan child, spatial co-location
        try:
            from .causal import link_new_node
            n_added = link_new_node(
                self._graph, node,
                session_id=request.session_id,
                plan_id=request.plan_id,
            )
            if n_added:
                log.debug("remember: auto-link added %d edge(s) for node %d",
                          n_added, node_id)
        except Exception as e:
            log.debug("remember: auto-link skipped for node %d: %s",
                      node_id, e)

        # 9. Text index — lightweight LLM-friendly line
        try:
            from ..storage.text_index import get_text_index
            get_text_index().append(node)
            log.debug("remember: text_index appended node %d", node_id)
        except Exception as e:
            log.debug("remember: text_index skipped for node %d: %s",
                      node_id, e)

        # 10. done — plan nodes are handled by early return above;
        # non-plan nodes go through graph_store + index pipeline.

        log.info("remember: node %d → \"%s\"", node_id, summary)
        return RememberResponse(node_id=node_id, message=f"Memory saved as node {node_id}")
