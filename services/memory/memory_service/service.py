"""Scribe Mem service (memgraph) — structured CKG memory for Robonix.

Runs as a robonix-api Service with MCP tool registration.
Entrypoint for rbnx boot: `python -m memory_service.service`

MCP tools (registered under robonix/service/memory/ alongside memsearch):
  - robonix/service/memory/remember       — write structured MemoryNode
  - robonix/service/memory/promote        — promote short-term → long-term

Runs in parallel with memsearch (save/search/compact) under the same
robonix/service/memory/ namespace so Pilot discovers both sets of tools.

Phase1: JSON-over-std_msgs/String (avoids protobuf codegen changes).
Phase2: structured IDL when contract schema is frozen.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# ── 0. Scribe logging setup ──────────────────────────────────────────────
from .scribe_log import setup_scribe_logging  # noqa: E402

_LOG_LEVEL = os.environ.get("MEMORY_LOG_LEVEL", "INFO").upper()
_LOG_DIR = os.environ.get("SCRIBE_LOG_DIR",
                           os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs"))

log = setup_scribe_logging(log_dir=_LOG_DIR, tag="service_memory", level=_LOG_LEVEL)

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
os.environ.setdefault("GLOG_minloglevel", "2")

log.info("scribe_mem: starting")


def _log_environment() -> None:
    log.info("python   : %s (%s)", sys.version.replace("\n", " "), sys.executable)
    log.info("cwd      : %s", os.getcwd())
    log.info("embedding: enabled=%s (set MEMGRAPH_ENABLE_EMBEDDING=1 to activate)",
             _ENABLE_EMBEDDING)
    log.info("clean_start: enabled=%s (graph/images only; plan memory always preserved)",
             not _KEEP_DATA)
    model_path = os.environ.get("EMBEDDING_MODEL_PATH", "")
    if model_path:
        log.info("embedding model path: %s (exists=%s)",
                 model_path, os.path.isdir(model_path))
    else:
        log.info("embedding model source: BGE-M3 ONNX (gpahal/bge-m3-onnx-int8)")


# ── 1. Core backend imports (no rbnx-api dependency) ───────────────────

from .core.types import (  # noqa: E402
    LogRecord, SpatialContext, ObjectCoord,
    TagFilter, TimeRange, RememberRequest, SearchRequest,
    CameraParams,
)
from .constants import SHOT_MIN_INTERVAL_NS  # noqa: E402
from .storage.graph_store import GraphStore  # noqa: E402
from .storage.tag_index import TagIndex  # noqa: E402
from .storage.vector_store import VectorStore  # noqa: E402
from .storage.object_timeline import ObjectTimeline  # noqa: E402
from .storage.embedding_config import EmbeddingModelConfig  # noqa: E402
from .storage.image_store import ImageStore  # noqa: E402
from .storage.mongo_backend import MongoBackend  # noqa: E402
from .storage.milvus_backend import MilvusBackend  # noqa: E402
from .storage.bge_embedder import BgeEmbedder  # noqa: E402
from .storage.translator import Translator  # noqa: E402
from .core.remember import RememberPipeline  # noqa: E402
from .core.retrieve import RetrievePipeline  # noqa: E402
from .core.compact import CompactPipeline  # noqa: E402
from .core import llm_search, observe  # noqa: E402
from .core.fusion import FusedSearch  # noqa: E402
from .core.verification import GoalVerification, capture_frame  # noqa: E402


def _validate_model_config() -> None:
    llm_search._llm_config()
    observe._vlm_config()


# The module-level HTTP hook can serve requests before Driver initialization.
_validate_model_config()

# ── 2. Backend construction ─────────────────────────────────────────────

# Phase1: local directory anchored to the package root (this file is at
# memory_service/service.py, so parent.parent = services/memory/).
# Override via AGENT_MEMORY_DIR env var to point elsewhere.
_DEFAULT_MEMORY_DIR = str(Path(__file__).resolve().parent.parent / "memory")
MEMORY_DIR = str(
    Path(os.environ.get("AGENT_MEMORY_DIR", _DEFAULT_MEMORY_DIR))
    .resolve()
)
IMAGES_DIR = os.getenv("MEMGRAPH_IMAGE_DIR", str(Path(__file__).resolve().parent.parent / "data" / "images"))

# ── 2a. Clean slate: wipe ephemeral data on every boot ────────────────
# The observation graph is ephemeral per session — delete the prior graph
# and all observation images so each rbnx boot starts from a clean state.
# Saved RTDL plan memory (ptdl_store.json) is deliberately preserved: it is
# long-term knowledge (successful plans to replay for repeated questions) and
# must survive a restart. Set MEMGRAPH_KEEP_DATA=1 to additionally preserve
# the observation graph (e.g. debugging persistence bugs).
_KEEP_DATA = os.environ.get("MEMGRAPH_KEEP_DATA", "0") in ("1", "true", "yes")

# Set MEMGRAPH_DISABLE_PLAN_MEMORY=1 to stop persisting RTDL plan memory.
# ptdl_remember (and mem_remember type=plan) become a no-op, so a plan is never
# written to ptdl_store.json.  Used when plan self-pollution must be excluded
# from retrieval experiments — with no plans saved, mem_search can't rank a
# near-verbatim plan query above the objects the VLM should actually see.
_DISABLE_PLAN_MEMORY = os.environ.get("MEMGRAPH_DISABLE_PLAN_MEMORY", "0") in ("1", "true", "yes")

def _clean_slate() -> None:
    """Delete graph_store.json and all image directories from prior runs.

    ``ptdl_store.json`` is intentionally left intact — saved plan memory is
    long-term and must survive a restart (see ptdl_store.py).
    """
    import shutil
    graph_json = os.path.join(MEMORY_DIR, "graph_store.json")
    if os.path.exists(graph_json):
        os.remove(graph_json)
        log.info("scribe_mem: cleaned %s", graph_json)

    images_dir = IMAGES_DIR
    if os.path.isdir(images_dir):
        count = 0
        for entry in os.listdir(images_dir):
            if entry == "plans":
                continue
            entry_path = os.path.join(images_dir, entry)
            try:
                if os.path.isdir(entry_path):
                    shutil.rmtree(entry_path, ignore_errors=True)
                else:
                    os.remove(entry_path)
                count += 1
            except OSError as e:
                log.debug("scribe_mem: clean_images: %s: %s", entry, e)
        if count:
            log.info("scribe_mem: cleaned %d entries from %s", count, images_dir)

def _reset_memory_state() -> None:
    """Clear all in-memory state AND persisted files (runtime reset).

    Used by POST /reset — wipes the graph, indices, images, and PTDL store
    without restarting the service.  Safe to call at any time (e.g. start
    of a recording session).
    """
    import shutil

    # 1. Clear graph in-memory + persist empty state
    _graph.clear_all()

    # 2. Rebuild empty tag/vector indices
    _tags.rebuild([])
    _vectors.rebuild([])

    # 3. Wipe persisted files (same as _clean_slate)
    graph_json = os.path.join(MEMORY_DIR, "graph_store.json")
    if os.path.exists(graph_json):
        os.remove(graph_json)

    if _MCP_AVAILABLE:
        _verification.searches.clear()
    _ptdl.clear()
    # PTDL deletion (explicit /reset) also clears plan vectors + Mongo plans.
    if _milvus is not None:
        _milvus.clear_kind("plan")
        _milvus.clear_kind("plan_failure")
    if _mongo is not None:
        _mongo.clear_failures()

    images_dir = IMAGES_DIR
    if os.path.isdir(images_dir):
        count = 0
        for entry in os.listdir(images_dir):
            entry_path = os.path.join(images_dir, entry)
            try:
                if os.path.isdir(entry_path):
                    shutil.rmtree(entry_path, ignore_errors=True)
                else:
                    os.remove(entry_path)
                count += 1
            except OSError as e:
                log.debug("scribe_mem: reset_images: %s: %s", entry, e)
        if count:
            log.info("scribe_mem: reset: cleaned %d entries from %s", count, images_dir)

    log.info("scribe_mem: reset complete — graph=%d nodes, tags=%d, vectors=%d",
             _graph.count(), _tags.count(), _vectors.count())


if not _KEEP_DATA:
    _clean_slate()

# ── 2b. Embedding toggle ──────────────────────────────────────────────
# Embedding (sentence-transformers / all-MiniLM-L6-v2) is OFF by default.
# Set MEMGRAPH_ENABLE_EMBEDDING=1 to load the model and enable the
# BM25+Cosine hybrid ranking path (Path B in retrieve.py).
_ENABLE_EMBEDDING = os.environ.get("MEMGRAPH_ENABLE_EMBEDDING", "0") in ("1", "true", "yes")

graph_type = "GraphStore"
idx_type = "TagIndex"
vec_type = "VectorStore(BM25 only)" if not _ENABLE_EMBEDDING else "VectorStore(BM25+Embedding)"
log.info("scribe_mem: graph_store → %s", os.path.join(MEMORY_DIR, "graph_store.json"))
log.info("scribe_mem: scribe_log  → %s", os.path.join(_LOG_DIR, "service_memory.log"))
log.info("scribe_mem: backend     → %s + %s + %s + ImageStore", graph_type, idx_type, vec_type)

_mongo = MongoBackend()
_milvus = MilvusBackend()
_bge = BgeEmbedder(EmbeddingModelConfig())
# Scene summaries are English; translate to Chinese before embedding so the
# scene vector matches Chinese queries (degrades to a no-op when unavailable).
_translator = Translator()

# Clean-start wipes the ephemeral scene data in every backend (Mongo scene
# nodes/edges + Milvus scene vectors). Plan memory (plan_tasks / kind="plan")
# is long-term and deliberately preserved.
if not _KEEP_DATA:
    _mongo.clear_scene()
    _mongo.clear_edges()
    _milvus.clear_kind("scene")

_graph = GraphStore(data_dir=MEMORY_DIR, mongo=_mongo, milvus=_milvus,
                    embedder=_bge, translator=_translator)
_tags = TagIndex()
_vectors = VectorStore(alpha=0.3, embedding_enabled=_ENABLE_EMBEDDING,
                       embedder=_bge if _ENABLE_EMBEDDING else None)
_images = ImageStore(image_root=IMAGES_DIR, mongo=_mongo)
_remember_pipe = RememberPipeline(_graph, _tags, _vectors, _images, translator=_translator)
_retrieve_pipe = RetrievePipeline(_graph, _tags, _vectors, image_store=_images)
_compact_pipe = CompactPipeline(_graph)

# Eagerly create the PTDL singleton wired to Mongo/Milvus so plan vectors
# join vector_search; later get_ptdl_store() calls return this instance.
from .storage.ptdl_store import get_ptdl_store as _get_ptdl_store  # noqa: E402
_ptdl = _get_ptdl_store(path=os.path.join(MEMORY_DIR, "ptdl_store.json"),
                        mongo=_mongo, milvus=_milvus, embedder=_bge)

# ── 2c. Scene Hook HTTP server ───────────────────────────────────────
# Must start at module level — rbnx boot calls robonix_api.Service.run()
# directly, bypassing main().  The server listens for raw JSON POSTs
# from Scene's ObjectWatchdog and Scene Hook (mcp_tools.py).
# Called AFTER _start_scene_hook_server is defined below.
# See line ~640 for the actual call.

# ── 3. Standalone API (MemoryService) — works without rbnx ─────────────


class MemoryService:
    """Scribe Mem service — manages the full memory lifecycle.

    Works standalone (for scripts) and also used by the rbnx MCP entrypoint.
    When data_dir is provided, creates independent stores + pipelines.
    """

    def __init__(self, data_dir: str = "",
                 embedding_config=None, alpha: float = 0.3):
        if data_dir:
            self.graph = GraphStore(data_dir=data_dir)
            self.tags = TagIndex()
            self.timeline = ObjectTimeline()
            ecfg = embedding_config or EmbeddingModelConfig()
            self.vectors = VectorStore(config=ecfg, alpha=alpha,
                                      embedding_enabled=_ENABLE_EMBEDDING)
        else:
            self.graph = _graph
            self.tags = _tags
            self.vectors = _vectors
            self.timeline = ObjectTimeline()
            self.timeline.rebuild(self.graph.get_nodes(self.graph.all_ids()))

        # Always create own pipelines bound to own stores
        self._images = ImageStore()
        self._remember_pipe = RememberPipeline(self.graph, self.tags, self.vectors,
                                               self._images,
                                               object_timeline=self.timeline)
        self._retrieve_pipe = RetrievePipeline(self.graph, self.tags, self.vectors)
        self._compact_pipe = CompactPipeline(self.graph)

    @property
    def is_initialized(self) -> bool:
        return True

    async def init(self, _cfg=None) -> str:
        _validate_model_config()
        nodes = [self.graph.get_node(nid) for nid in self.graph.all_ids()]
        nodes = [n for n in nodes if n is not None]
        self.tags.rebuild(nodes)
        self.timeline.rebuild(nodes)
        vec_triples = [(n.node_id, n.embedding, n.summary) for n in nodes]
        self.vectors.rebuild(vec_triples)
        log.info("init: rebuilt indices for %d nodes", len(nodes))
        return "ok"

    async def remember(self, session_id: str, plan_id: str,
                       log_record, spatial=None, parent_node_id=None,
                       kv=None):
        req = RememberRequest(
            session_id=session_id, plan_id=plan_id, log_record=log_record,
            spatial=spatial, parent_node_id=parent_node_id, kv=kv or {},
        )
        return await self._remember_pipe.execute(req)

    async def search(self, query: str, tags=None, top_k: int = 5,
                     alpha=None, time_range=None, require_executable: bool = False):
        req = SearchRequest(
            query=query, tags=tags, top_k=top_k, alpha=alpha,
            time_range=time_range, require_executable=require_executable,
        )
        return await self._retrieve_pipe.execute(req)

    async def compact(self):
        return await self._compact_pipe.execute()

    async def remember_from_log(self, session_id: str, plan_id: str,
                                level: str, tag: str, msg: str,
                                objects=None, parent_node_id=None,
                                spatial_origin: str = ""):
        """Build a memory record while preserving explicit spatial origin."""
        lr = LogRecord(level=level, tag=tag, msg=msg)
        spatial = None
        if objects:
            spatial = SpatialContext(
                objects=[ObjectCoord(obj_id=o[0], label=o[1],
                                     x=o[2] if len(o)>2 else 0,
                                     y=o[3] if len(o)>3 else 0,
                                     z=o[4] if len(o)>4 else 0)
                         for o in objects],
                origin=spatial_origin,
            )
        resp = await self.remember(session_id, plan_id, lr,
                                   spatial=spatial, parent_node_id=parent_node_id)
        return resp.node_id

    async def search_as_dicts(self, query: str, top_k: int = 5,
                              tag_filter=None):
        tf = TagFilter.from_dict(tag_filter) if tag_filter else None
        resp = await self.search(query, tags=tf, top_k=top_k)
        return [n.to_dict() for n in resp.nodes]


# ── 4. rbnx MCP entrypoint ──────────────────────────────────────────────
# Register MCP tools via robonix-api at module level so get_type_hints()
# can resolve String/Empty from globalns. Wrapped in try/except so the
# MemoryService class is still importable without robonix_api installed.

_MCP_AVAILABLE = False
try:
    from robonix_api import Service, Ok  # noqa: E402, F811
    from std_msgs_mcp import Empty, String  # noqa: E402
    _MCP_AVAILABLE = True
except ImportError:
    log.info("robonix_api not available — MCP server disabled "
             "(standalone/script mode OK)")


if _MCP_AVAILABLE:
    _memory_svc = Service(id="memgraph", namespace="robonix/service/memory")
    _verification = GoalVerification(_ptdl, _images, lambda: capture_frame(_memory_svc.id))
    _indices_initialized = False

    # ── JSON response helpers ──────────────────────────────────────────

    def _json_ok(obj: dict) -> String:
        """Encode a success response dict as JSON-over-String."""
        return String(data=json.dumps(obj, ensure_ascii=False))

    def _json_error(message: str, *, ctx: str = "") -> String:
        """Encode an error response as JSON-over-String."""
        if ctx:
            log.warning("MCP %s error: %s", ctx, message)
        else:
            log.warning("MCP error: %s", message)
        return String(data=json.dumps({"error": message}))

    def _std_time(ns: int) -> str:
        """Render a nanosecond timestamp as local wall-clock time."""
        return datetime.fromtimestamp(ns / 1e9).strftime("%Y-%m-%d %H:%M:%S")

    def _safety_notes(payload: dict) -> list:
        """Distinct non-empty safety notes on a node's objects (Demo 4)."""
        notes: list = []
        for o in (payload.get("spatial_data") or {}).get("objects", []):
            note = (o.get("safety_note") or "").strip()
            if note:
                item = f"{o.get('label', '')} ({o.get('obj_id', '')}): {note}"
                if item not in notes:
                    notes.append(item)
        return notes

    def _compact_mem_search_text(result: dict) -> str:
        """Render a mem_search result as a short plain-text block for Pilot.

        The structured payloads (raw_log, tags, rtdl_plan, …) can push the
        JSON into thousands of characters; Pilot's tool-result compaction then
        truncates the head and drops the trailing ``vlm_answer``.  Keeping only
        ``score`` + wall-clock time + ``summary_zh`` (+ the VLM verdict) is a
        few hundred characters, so the VLM answer survives intact.
        """
        lines = []
        for r in result.get("results", []):
            kind = r.get("kind", "")
            payload = r.get(kind) or {}
            if kind == "plan":
                summary = payload.get("query", "")
                if payload.get("goal_status"):
                    summary += f" [{payload['goal_status']}] {payload.get('goal_reason', '')}"
            elif kind == "plan_failure":
                summary = payload.get("failure_summary", "")
            else:
                summary = payload.get("summary_zh") or payload.get("summary", "")
                if kind == "scene":
                    spatial = payload.get("spatial_data") or {}
                    labels = []
                    for obj in spatial.get("objects", []):
                        if obj.get("obj_id"):
                            label = f"{obj['label']} ({obj['obj_id']})"
                            if spatial.get("origin") and all(isinstance(obj.get(k), (float, int)) for k in ("x", "y", "z")):
                                label += f" @ {spatial['origin']} ({obj['x']:.2f}, {obj['y']:.2f}, {obj['z']:.2f})"
                            labels.append(label)
                    if labels:
                        summary += " [" + ", ".join(labels) + "]"
                notes = _safety_notes(payload)
                if notes:
                    summary = f"{summary} [safety: {'; '.join(notes)}]"
            lines.append(f"score {r.get('score')} "
                         f"time {_std_time(r.get('timestamp', 0))} "
                         f"summary {summary}")
        vlm = result.get("vlm_answer", "")
        if vlm:
            lines.append(f"VLM {vlm}")
        return "\n".join(lines)

    def _parse_json(data: str, *, ctx: str = "") -> dict | None:
        """Parse JSON from the wire, returning None on failure (error already emitted)."""
        try:
            return json.loads(data)  # type: ignore[no-any-return]
        except json.JSONDecodeError as e:
            log.warning("MCP %s: invalid JSON (%d chars): %s",
                        ctx, len(data), e)
            return None

    def _relative_window_ns(relative: str) -> tuple:
        """Translate a relative-time keyword into a ``(start_ts, end_ts)``
        nanosecond window aligned to local calendar boundaries.

        Consistent with ``time.time_ns()`` (UTC epoch ns), so it filters the
        ``timestamp_ns`` values written by ptdl_store.  Supports the English
        keywords the VLM is told to use plus the common Chinese equivalents.
        """
        import datetime
        now = datetime.datetime.now()
        today_start = datetime.datetime.combine(now.date(), datetime.time.min)
        rel = (relative or "").strip().lower()
        if rel in ("today", "今天", "今日"):
            start, end = today_start, now
        elif rel in ("yesterday", "昨天", "昨日"):
            start = today_start - datetime.timedelta(days=1)
            end = today_start
        elif rel in ("last_week", "last week", "past_week", "上周"):
            start = now - datetime.timedelta(days=7)
            end = now
        elif rel in ("last_month", "last month", "上月"):
            start = now - datetime.timedelta(days=30)
            end = now
        else:
            raise ValueError(
                f"unsupported relative_time: {relative!r} "
                "(use today / yesterday / last_week)"
            )
        return int(start.timestamp() * 1e9), int(end.timestamp() * 1e9)

    def _lean_node(node) -> dict:
        """Serialize a node for vector_search — no images/frame_ts/embedding."""
        d = node.to_dict()
        for k in ("embedding", "image_refs", "frame_ts",
                  "depth_refs", "video_clip_refs"):
            d.pop(k, None)
        return d

    # ── MCP tool handlers ──────────────────────────────────────────────

    @_memory_svc.mcp("robonix/service/memory/remember")
    async def _mcp_remember(msg: String) -> String:
        """Write a structured memory node into the CKG (Causal Knowledge Graph).

        Observations are saved AUTOMATICALLY — when scene.list_objects detects
        objects, the Scene service captures the camera frame and saves
        everything to memory.  Do NOT call remember after list_objects
        or camera_snapshot — it is already handled for you.

        Use remember only for EXPLICIT saves: user preferences ("the user
        likes the red cup"), action results ("grasp succeeded"), navigation
        events, or any fact the robot should recall later.

        Each node is automatically tagged across four dimensions (spatial /
        behavioural / cognitive / optimisation) and embedded for hybrid
        BM25+vector search.

        Request JSON schema:
        {
          "session_id":    "<session uuid>",           // required
          "plan_id":       "<plan uuid>",              // required
          "log_record": {                              // required
            "ts":    1765432100123456789,  // ns timestamp (0 = now)
            "level": "Info",               // Debug|Info|Warn|Error
            "tag":   "exec",               // source provider_id
            "msg":   "grasped red cup in kitchen"
          },
          "spatial": {                               // optional
            "origin":  "frame_from_scene",
            "objects": [
              {"obj_id": "scene.obj.cup_001", "label": "red cup",
               "x": 1.0, "y": 2.0, "z": 0.8}
            ]
          },
          "parent_node_id": 5,           // optional — causal parent
          "image_base64": "<base64>",    // optional — manual image attach
          "depth_base64": "<base64>",    // optional — depth frame (P0: logged, not persisted)
          "camera_params": {             // optional — capture intrinsics + pose
            "fx": 554.0, "fy": 554.0, "cx": 320.0, "cy": 240.0,
            "width": 640, "height": 480,
            "depth_scale": 0.001, "camera_type": "rgb",
            "camera_pose": {"x": 0.0, "y": 0.0, "z": 0.0,
                            "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
          },
          "time_range": {                 // optional — observation window (ns)
            "start_ts": 1765432100123456789,
            "end_ts":   1765432100123456789
          },
          "kv": {}                        // optional — extra metadata
        }

        Response JSON: {"node_id": 42, "message": "Memory saved as node 42"}
        On error:       {"error": "<description>"}
        """
        req_dict = _parse_json(msg.data, ctx="remember")
        if req_dict is None:
            return _json_error("Invalid JSON in request body", ctx="remember")

        session_id = req_dict.get("session_id")
        plan_id = req_dict.get("plan_id")
        b64_len = len(req_dict.get("image_base64", ""))
        n_objs = len((req_dict.get("spatial") or {}).get("objects", []))
        log.info("API remember: sid=%s pid=%s tag=%s msg=\"%s\" (%s chars) "
                 "has_image=%s b64len=%d objects=%d",
                 session_id, plan_id,
                 req_dict.get("log_record", {}).get("tag", "?"),
                 (req_dict.get("log_record", {}).get("msg", "") or "")[:60],
                 str(len(req_dict.get("log_record", {}).get("msg", ""))),
                 "yes" if req_dict.get("image_base64") else "no",
                 b64_len, n_objs)

        if not session_id or not plan_id:
            return _json_error(
                "Missing required fields: session_id and plan_id must be non-empty strings",
                ctx="remember",
            )

        raw = req_dict.get("log_record")
        if not raw or not isinstance(raw, dict):
            return _json_error("Missing required field: log_record must be a dict",
                              ctx="remember")

        try:
            lr = LogRecord.from_dict(raw)
        except Exception as e:
            return _json_error(f"Invalid log_record: {e}", ctx="remember")

        spatial = None
        if req_dict.get("spatial"):
            try:
                spatial = SpatialContext.from_dict(req_dict["spatial"])
            except Exception as e:
                return _json_error(f"Invalid spatial: {e}", ctx="remember")

        camera_params = None
        if req_dict.get("camera_params"):
            try:
                camera_params = CameraParams.from_dict(req_dict["camera_params"])
            except Exception as e:
                return _json_error(f"Invalid camera_params: {e}", ctx="remember")

        time_range = None
        if req_dict.get("time_range"):
            try:
                tr = req_dict["time_range"]
                time_range = TimeRange(
                    start_ts=int(tr.get("start_ts", 0)),
                    end_ts=int(tr.get("end_ts", 0)),
                )
            except (TypeError, ValueError) as e:
                return _json_error(f"Invalid time_range: {e}", ctx="remember")

        request = RememberRequest(
            session_id=session_id,
            plan_id=plan_id,
            log_record=lr,
            spatial=spatial,
            parent_node_id=req_dict.get("parent_node_id"),
            image_base64=req_dict.get("image_base64", ""),
            depth_base64=req_dict.get("depth_base64", ""),
            camera_params=camera_params,
            time_range=time_range,
            kv=req_dict.get("kv") if isinstance(req_dict.get("kv"), dict) else {},
        )
        resp = await _remember_pipe.execute(request)
        node = _graph.get_node(resp.node_id)
        summary = node.summary if node else "?"
        log.info("API remember: sid=%s pid=%s node_id=%s summary=\"%s\"",
                 request.session_id, request.plan_id, str(resp.node_id), summary)
        return _json_ok({"node_id": resp.node_id, "message": resp.message})

    @_memory_svc.mcp("robonix/service/memory/promote")
    async def _mcp_compact(msg: Empty) -> String:
        """Promote overflowing ShortTerm memory nodes (oldest first) to LongTerm.

        The compaction threshold defaults to 50 ShortTerm nodes.  When the
        count exceeds the threshold the oldest ShortTerm nodes are promoted
        to the LongTerm ID range (1000+).  This keeps the retrieval index
        fast — ShortTerm nodes are a small hot set; LongTerm nodes are the
        persistent archive.

        Takes no parameters (Empty trigger).

        Response JSON:
        {
          "summary":          "Compacted 7 short-term nodes → long-term (50 remaining, 65 total).",
          "nodes_compacted":  7
        }
        """
        _ = msg
        log.info("API compact: trigger (%d nodes total, %d tags indexed)",
                 _graph.count(), _tags.count())
        resp = await _compact_pipe.execute()
        log.info("API compact: done — %d compacted (%d total)",
                 resp.nodes_compacted, _graph.count())
        return _json_ok({"summary": resp.summary, "nodes_compacted": resp.nodes_compacted})

    @_memory_svc.mcp("robonix/service/memory/ptdl_remember")
    async def _mcp_ptdl_remember(msg: String) -> String:
        """Save RTDL planning rounds. Supply session_id, task_id, the original query
        and ordered plans. Include final_text only when the task closes to capture
        the current frame and queue verification. The response includes execution_id.
        Legacy callers may still supply query, description, steps and plan_id.
        """
        if _DISABLE_PLAN_MEMORY:
            log.info("API ptdl_remember: skipped (plan memory disabled)")
            return _json_ok({"ok": True, "skipped": True,
                             "message": "plan memory disabled"})
        req_dict = _parse_json(msg.data, ctx="ptdl_remember")
        if req_dict is None:
            return _json_error("Invalid JSON", ctx="ptdl_remember")

        if not isinstance(req_dict, dict):
            return _json_error("Expected an object", ctx="ptdl_remember")
        messages = req_dict.get("message_ids", [])
        if not isinstance(messages, list) or not all(isinstance(m, str) and m for m in messages):
            return _json_error("Expected a list of message IDs", ctx="ptdl_remember")
        if req_dict.get("discard_searches") is True:
            session, task = req_dict.get("session_id"), req_dict.get("task_id", "")
            ids = req_dict.get("plan_ids", [])
            if not (isinstance(session, str) and session and isinstance(task, str)
                    and isinstance(ids, list) and all(isinstance(p, str) and p for p in ids)
                    and (task or ids)):
                return _json_error("Expected session_id and task_id or plan_ids", ctx="ptdl_remember")
            await asyncio.to_thread(_verification.discard, session, task, req_dict.get("plan_ids"), messages)
            return _json_ok({"ok": True})

        query = req_dict.get("query")
        if not isinstance(query, str) or not query.strip():
            return _json_error("Missing required field: query", ctx="ptdl_remember")

        if "task_id" in req_dict or "final_text" in req_dict:
            session, task = req_dict.get("session_id"), req_dict.get("task_id")
            plans = req_dict.get("plans")
            if not all(isinstance(s, str) and s.strip() for s in (session, task)):
                return _json_error("Expected session_id and task_id", ctx="ptdl_remember")
            if not isinstance(plans, list) or (not plans and "final_text" not in req_dict) or not all(
                isinstance(p, dict) and isinstance(p.get("plan_id"), str) and p["plan_id"]
                and isinstance(p.get("rtdl_plan"), str) and p["rtdl_plan"]
                and isinstance(p.get("description", ""), str) for p in plans
            ):
                return _json_error("Expected ordered RTDL plan records", ctx="ptdl_remember")
            if "final_text" in req_dict:
                if not isinstance(req_dict["final_text"], str):
                    return _json_error("Expected final_text string", ctx="ptdl_remember")
                key = await asyncio.to_thread(_verification.save, session, task, query, plans,
                                              req_dict["final_text"], messages)
            else:
                key = await asyncio.to_thread(_verification.save_round, session, task, query, plans)
            return _json_ok({"ok": True, "execution_id": key})

        query = query.strip()
        steps = req_dict.get("steps")
        if not steps or not isinstance(steps, list):
            steps = []

        from .storage.ptdl_store import get_ptdl_store
        ptdl = get_ptdl_store()
        ptdl.add(
            query=query,
            description=req_dict.get("description", ""),
            steps=steps,
            plan_count=int(req_dict.get("plan_count", 1)),
            canceled_count=int(req_dict.get("canceled_count", 0)),
            rtdl_plan=req_dict.get("rtdl_plan"),
            raw_rtdl=req_dict.get("raw_rtdl"),
            plan_id=req_dict.get("plan_id"),
        )
        log.info("API ptdl_remember: \"%s\" (%d steps)", query, len(steps))
        return _json_ok({"ok": True, "message": f"Plan saved: \"{query}\" ({len(steps)} steps)"})

    @_memory_svc.mcp("robonix/service/memory/ptdl_retrieve")
    async def _mcp_ptdl_retrieve(msg: String) -> String:
        """Search previously saved RTDL plans by keyword match.

        Returns the top-N matching plans from ptdl_store.json.  Does NOT
        search the main CKG graph — only standalone plan records.

        Explicit opt-in: set ``ROBONIX_MEMORY_PREFETCH_ENABLED=1`` to enable
        this path; when disabled (default), Pilot skips plan retrieval entirely.

        Request JSON schema:
        {
          "query":  "去厨房",     // required — search query
          "top_k":  5              // optional — max results (default 5)
        }

        Response JSON:
        {
          "plans": [
            {
              "query": "去厨房拿可乐",
              "description": "navigate→grasp→return",
              "steps": ["1. [nav] navigate to kitchen", ...],
              "timestamp_ns": 1785600000000000000,
              "plan_count": 1,
              "canceled_count": 0
            }
          ]
        }
        """
        req_dict = _parse_json(msg.data, ctx="ptdl_retrieve")
        if req_dict is None:
            return _json_error("Invalid JSON", ctx="ptdl_retrieve")

        query = (req_dict.get("query") or "").strip()
        if not query:
            return _json_error("Missing required field: query", ctx="ptdl_retrieve")

        try:
            top_k = max(1, min(int(req_dict.get("top_k", 5)), 20))
        except (TypeError, ValueError):
            return _json_error("Invalid top_k", ctx="ptdl_retrieve")

        from .storage.ptdl_store import get_ptdl_store
        ptdl = get_ptdl_store()
        plans = ptdl.search(query=query, top_k=top_k, replay_only=req_dict.get("replay_only") is True)
        log.info("API ptdl_retrieve: \"%s\" → %d plans", query[:80], len(plans))
        return _json_ok({"plans": plans})

    @_memory_svc.mcp("robonix/service/memory/search_history")
    async def _mcp_search_history(msg: String) -> String:
        """Search the robot's task history by time — answer questions like
        "我昨天/今天/上周做过什么任务？" (what tasks did I do …).

        Reads the standalone plan store (ptdl_store.json), where each record
        is one user task (its ``query``) saved with a ``timestamp_ns``.
        Returns a summary list (query / description / timestamp_ns /
        plan_count / canceled_count), most-recent-first.  It does NOT search
        the observation CKG graph.

        Time window — give exactly one of:
        - ``relative_time``: "today" | "yesterday" | "last_week" (also
          accepts "last_month").  Preferred: the server converts the keyword
          to a nanosecond window for you.  Map the user's words directly:
          "今天" → "today", "昨天" → "yesterday", "上周/最近一周" → "last_week".
        - ``time_range``: {"start_ts": <ns>, "end_ts": <ns>} — explicit
          nanosecond window; ``end_ts`` 0 means "until now".  Used only when
          you already have concrete epoch-ns timestamps.

        Request JSON schema (both time fields optional — omit both to list
        all tasks):
        {
          "relative_time": "yesterday"
          // or: "time_range": {"start_ts": 1792389000000000000, "end_ts": 0}
        }

        Response JSON:
        {
          "tasks": [
            {
              "query": "去厨房拿水杯",
              "description": "navigate→grasp→return",
              "timestamp_ns": 1792389521574177139,
              "plan_count": 18,
              "canceled_count": 0
            }
          ]
        }
        On error: {"error": "<description>"}
        """
        req_dict = _parse_json(msg.data, ctx="search_history")
        if req_dict is None:
            return _json_error("Invalid JSON in request body", ctx="search_history")

        start_ts = 0
        end_ts = 0
        tr = req_dict.get("time_range")
        rel = req_dict.get("relative_time")
        # The VLM sometimes puts the relative keyword inside ``time_range``
        # (e.g. {"time_range": "yesterday"}) instead of ``relative_time``.
        # Treat a bare string there as a relative keyword too.
        if isinstance(tr, str) and tr.strip():
            rel = tr
            tr = None
        if isinstance(tr, dict):
            try:
                start_ts = int(tr.get("start_ts", 0))
                end_ts = int(tr.get("end_ts", 0))
            except (TypeError, ValueError) as e:
                return _json_error(f"Invalid time_range: {e}", ctx="search_history")
        elif rel:
            try:
                start_ts, end_ts = _relative_window_ns(str(rel))
            except ValueError as e:
                return _json_error(str(e), ctx="search_history")

        from .storage.ptdl_store import get_ptdl_store
        ptdl = get_ptdl_store()
        entries = ptdl.search_by_time(start_ts=start_ts, end_ts=end_ts)

        tasks = [
            {
                "query": e.get("query", ""),
                "description": e.get("description", ""),
                "timestamp_ns": int(e.get("timestamp_ns") or 0),
                "plan_count": int(e.get("plan_count") or 0),
                "canceled_count": int(e.get("canceled_count") or 0),
                **{k: e[k] for k in ("execution_id", "verification_pending", "goal_status", "goal_reason") if k in e},
            }
            for e in entries
        ]
        log.info("API search_history: window=[%d, %d] → %d tasks",
                 start_ts, end_ts, len(tasks))
        return _json_ok({"tasks": tasks})

    @_memory_svc.mcp("robonix/service/memory/list_mem_objects")
    async def _mcp_list_mem_objects(msg: String) -> String:
        """List distinct objects in saved scene memory. Send data="{}" for counts and the first page, or set label, limit (1–20) and after (previous next_after). Use obj_id with object_history for earlier observations."""
        args = _parse_json(msg.data or "{}", ctx="list_mem_objects")
        if not isinstance(args, dict):
            return _json_error("Expected an object", ctx="list_mem_objects")
        label, after, limit = args.get("label", ""), args.get("after", ""), args.get("limit", 8)
        if not isinstance(label, str) or not isinstance(after, str) or type(limit) is not int:
            return _json_error("Expected string label and after, and integer limit", ctx="list_mem_objects")
        return _json_ok(await asyncio.to_thread(_graph.list_mem_objects, label, limit, after))

    @_memory_svc.mcp("robonix/service/memory/object_history")
    async def _mcp_object_history(msg: String) -> String:
        """Read one object's cross-time history or diff (design §2 ObjectTimeline).

        ``obj_id`` is the stable object key (``ObjectCoord.obj_id``).  Two ops:

        - ``op="history"`` → the object's snapshots, most-recent-first;
          ``limit`` caps the count (0 = all).
        - ``op="diff"``   → the two most-recent snapshots plus ``delta``
          (``dx``/``dy``/``dz`` and Euclidean ``distance``) — the primitive
          behind "was the globe moved since yesterday?".

        Request JSON:
        {
          "obj_id": "exhibit.globe_001",   // required — stable object key
          "op":     "diff",                 // "history" | "diff" (default "history")
          "limit":  5                       // history only
        }

        Response JSON (history):
        { "obj_id": "…", "count": 2, "history": [ {node_id, timestamp, label, x, y, z} ] }
        Response JSON (diff):
        { "obj_id": "…", "latest": {…}, "previous": {…}, "delta": {"dx","dy","dz","distance"} }
        """
        req_dict = _parse_json(msg.data, ctx="object_history")
        if not isinstance(req_dict, dict):
            return _json_error("Expected an object", ctx="object_history")

        obj_id = req_dict.get("obj_id")
        if not isinstance(obj_id, str) or not obj_id.strip():
            return _json_error("Missing required field: obj_id", ctx="object_history")
        obj_id = obj_id.strip()

        op = str(req_dict.get("op") or "history").strip().lower()
        if op not in ("history", "diff"):
            return _json_error("Invalid op: must be history | diff", ctx="object_history")

        try:
            limit = max(0, int(req_dict.get("limit", 0)))
        except (TypeError, ValueError):
            return _json_error("Invalid limit", ctx="object_history")

        return _json_ok(await asyncio.to_thread(_graph.scene_object_history, obj_id, op, limit))

    @_memory_svc.mcp("robonix/service/memory/set_object_safety_note")
    async def _mcp_set_object_safety_note(msg: String) -> String:
        """Set (or clear) the safety description of an object in memory (Demo 4).

        ``safety_note`` is a stable property of ``obj_id`` (``ObjectCoord.obj_id``).
        It is stored on every observation node that carries that object, folds
        into the object's vector embedding, and is returned by ``mem_search`` /
        scene retrieval.  Pass an empty ``safety_note`` to clear it.

        Request JSON:
        {
          "obj_id":       "demo34.obj.knife_001",   // required — stable object key
          "safety_note":  "blade is sharp — hold by the grip"  // empty = clear
        }

        Response JSON:
        {"obj_id": "demo34.obj.knife_001", "safety_note": "…", "updated_nodes": 2}
        On error: {"error": "<description>"}
        """
        req_dict = _parse_json(msg.data, ctx="set_object_safety_note")
        if req_dict is None:
            return _json_error("Invalid JSON", ctx="set_object_safety_note")

        obj_id = req_dict.get("obj_id")
        if not isinstance(obj_id, str) or not obj_id.strip():
            return _json_error("Missing required field: obj_id", ctx="set_object_safety_note")
        obj_id = obj_id.strip()

        if not isinstance(req_dict.get("safety_note"), str):
            return _json_error("Expected safety_note string (empty to clear)", ctx="set_object_safety_note")
        safety_note = req_dict["safety_note"].strip()
        updated = await asyncio.to_thread(_graph.set_object_safety_note, obj_id, safety_note)
        log.info("API set_object_safety_note: obj_id=%r note=%r → %d node(s)",
                 obj_id, safety_note, updated)
        return _json_ok({
            "obj_id": obj_id,
            "safety_note": safety_note,
            "updated_nodes": updated,
        })

    @_memory_svc.mcp("robonix/service/memory/mem_remember")
    async def _mcp_mem_remember(msg: String) -> String:
        """Unified write tool (design §6.5) — dispatch on ``type``.

        ``type="memory"`` (default) → the CKG remember path (same schema as
        ``remember``); ``type="plan"`` → the ptdl plan path (same schema as
        ``ptdl_remember``).  The ``type`` key is ignored by the delegated
        legacy handlers, so no payload rewrite is needed.

        Request JSON:
          { "type": "memory", ...remember fields... }
          { "type": "plan",   ...ptdl_remember fields... }

        Response: the delegated handler's response verbatim.
        """
        req_dict = _parse_json(msg.data, ctx="mem_remember")
        if req_dict is None:
            return _json_error("Invalid JSON", ctx="mem_remember")

        typ = (req_dict.get("type") or "memory").strip().lower()
        if typ == "plan":
            if req_dict.get("discard_searches"):
                return _json_error("Discard requests belong to ptdl_remember", ctx="mem_remember")
            return await _mcp_ptdl_remember(msg)
        if typ == "memory":
            return await _mcp_remember(msg)
        return _json_error("Invalid type: must be memory | plan", ctx="mem_remember")

    @_memory_svc.mcp("robonix/service/memory/mem_search")
    async def _mcp_mem_search(msg: String) -> String:
        """Search long-term memory for objects and past observations. Use this
        FIRST for find-object questions ("where is my ...", color / position /
        attribute) and for before/after comparisons ("did the globe move/rotate",
        "has it changed"). It recalls matching observations and, with vlm_qa on,
        has a VLM judge the recalled images. Prefer it over scene exploration.

        Runs several retrieval routes over a pre-filtered candidate set —
        vector (Milvus), keyword (BM25), tag (Jaccard), causal (parent/child
        expansion) and optional llm re-rank — then fuses their rankings with
        RRF and returns the re-ranked top-k.  Old tools stay in parallel.

        Request JSON:
        {
          "query":  "was the globe moved?",   // required — recall intent
          "top_k":   5,
          "domain":  "all",                    // all | memory | scene | plan
          "routes":  ["vector","keyword","tag","causal"],  // add "llm" to opt in
          "fusion":  "rrf",                    // rrf | linear
          "route_weights": {"vector": 1.0},    // optional per-route weight
          "tags":    {"scene_type": "kitchen", "objects": ["cup"]},  // optional
          "time":    {"relative_time": "today"} | {"start_ts": <ns>, "end_ts": <ns>},
          "gap":     0.05,                     // optional — similarity gap for
                                               // "not much different" selection
          "vlm_qa":  true                      // default ON — multi-image VLM answer
        }

        Response (compact plain text, one line per hit, then the VLM verdict):
        score 0.04918 time 2026-11-18 17:26:11 summary 地球仪
        score 0.048387 time 2026-11-18 17:26:16 summary 地球仪
        VLM The robot detected two globes (地球仪) in the scene. ...

        ``time`` is the node timestamp rendered as local wall-clock time;
        ``summary`` is ``summary_zh`` (falling back to ``summary``, or the
        plan ``query``).  The structured ``doc_id``/``kind``/``similarity``/
        ``route_scores``/``ambiguous`` fields and the heavy payloads are
        dropped so the whole reply stays a few hundred characters — Pilot's
        tool-result compaction truncates long JSON and used to cut the
        trailing ``vlm_answer``.  With ``vlm_qa`` (default ON), the ambiguous
        results — not a fixed top-3 — are sent to the VLM together.
        """
        started = time.time_ns()
        req_dict = _parse_json(msg.data, ctx="mem_search")
        if req_dict is None:
            # The planner sometimes sends the query as a bare string rather than
            # a JSON object (e.g. `{"data": "红色的背包 backpack 位置"}`).  Treat
            # that raw text as the query literal so the recall still runs.
            raw = (msg.data or "").strip()
            if raw and not raw.startswith(("{", "[")):
                req_dict = {"query": raw}
            else:
                return _json_error("Invalid JSON", ctx="mem_search")

        if not isinstance(req_dict, dict) or not isinstance(req_dict.get("query", ""), str):
            return _json_error("Expected a query string", ctx="mem_search")
        query = (req_dict.get("query") or "").strip()
        if not query:
            return _json_error("Missing required field: query", ctx="mem_search")

        domain = (req_dict.get("domain") or "all").strip().lower()
        if domain not in ("all", "memory", "scene", "plan"):
            return _json_error("Invalid domain: must be all | memory | scene | plan",
                              ctx="mem_search")

        try:
            top_k = max(1, min(int(req_dict.get("top_k", 5)), 100))
        except (TypeError, ValueError):
            return _json_error("Invalid top_k", ctx="mem_search")

        fusion = (req_dict.get("fusion") or "rrf").strip().lower()
        if fusion not in ("rrf", "linear"):
            return _json_error("Invalid fusion: must be rrf | linear", ctx="mem_search")

        routes = req_dict.get("routes")
        if routes is not None and not isinstance(routes, list):
            return _json_error("Invalid routes: must be a list", ctx="mem_search")
        route_weights = req_dict.get("route_weights") or {}
        if not isinstance(route_weights, dict):
            return _json_error("Invalid route_weights", ctx="mem_search")

        tags_filter = None
        if req_dict.get("tags"):
            try:
                tags_filter = TagFilter.from_dict(req_dict["tags"])
            except Exception as e:
                return _json_error(f"Invalid tags: {e}", ctx="mem_search")

        # similarity gap for "not much different" selection (default 0.05).
        gap = req_dict.get("gap", 0.05)
        if gap is not None:
            try:
                gap = float(gap)
                if not (0.0 <= gap <= 1.0):
                    return _json_error("Invalid gap: must be a number in [0, 1]",
                                       ctx="mem_search")
            except (TypeError, ValueError):
                return _json_error("Invalid gap: must be a number in [0, 1]",
                                   ctx="mem_search")

        # time window: relative_time keyword OR explicit start/end ns
        time_range = None
        time_spec = req_dict.get("time") if isinstance(req_dict.get("time"), dict) else {}
        if req_dict.get("relative_time"):
            try:
                time_range = _relative_window_ns(req_dict["relative_time"])
            except ValueError as e:
                return _json_error(str(e), ctx="mem_search")
        elif time_spec.get("start_ts") or time_spec.get("end_ts"):
            try:
                time_range = (int(time_spec.get("start_ts", 0)),
                              int(time_spec.get("end_ts", 0)))
            except (TypeError, ValueError):
                return _json_error("Invalid time window", ctx="mem_search")

        safety_only = domain == "scene" and req_dict.get("safety_notes_only") is True
        visual = req_dict.get("vlm_qa", True)
        if not isinstance(visual, bool):
            return _json_error("Expected boolean vlm_qa", ctx="mem_search")
        sent, sources = [], []

        async def finish(reply, note=""):
            if not _DISABLE_PLAN_MEMORY and req_dict.get("session_id") and req_dict.get("call_id"):
                evidence = dict(query=query, vlm_qa=visual, text=reply.data,
                                images=[dict(sources[i], url=url) for i, url in sent])
                if note:
                    evidence["note"] = note
                await asyncio.to_thread(_verification.searches.record, req_dict, evidence, started)
            return reply

        if safety_only:
            matched = _graph.matching_safety_notes(query)
            if matched:
                return await finish(_json_ok({"objects": matched}))
        searcher = FusedSearch(
            graph=_graph, tags=_tags, vectors=_vectors,
            milvus=_milvus, ptdl=_ptdl, bge=_bge,
        )
        try:
            result = await searcher.search(
                query, top_k=top_k, domain=domain, routes=routes,
                fusion=fusion, route_weights=route_weights,
                tags_filter=tags_filter, time_range=time_range,
                gap=gap,
            )
        except Exception as e:
            log.warning("API mem_search failed: %s: %s", type(e).__name__, e)
            return await finish(_json_error(f"Search failed: {e}", ctx="mem_search"), "Search failed")

        if safety_only:
            return await finish(_json_ok({"objects": _graph.matching_safety_notes(query, result["results"])}))

        # multi-image VLM answer over the ambiguous ("not much different")
        # hits; fall back to the top few when none are ambiguous.  Defaults to
        # ON — callers opt out by passing vlm_qa=false explicitly.
        note = ""
        if visual:
            image_paths: list = []
            contexts: list = []
            # vlm_qa only applies to results that carry an image (memory/scene
            # nodes).  Plan records have a hash doc_id and no image, and a
            # near-verbatim plan query can rank above the objects we actually
            # want to show the VLM — so drop them before the ambiguity window,
            # otherwise a lone high-sim plan crowds out the bags/door.
            image_results = [r for r in result["results"]
                             if str(r.get("doc_id", "")).isdigit()]
            selected = [r for r in image_results if r.get("ambiguous")]
            if not selected:
                from .core.observe import VLM_QA_MAX_IMAGES
                selected = image_results[:VLM_QA_MAX_IMAGES]
            for r in selected:
                doc = r.get("doc_id", "")
                if not doc.isdigit():
                    continue
                node = _graph.get_node(int(doc))
                if node is None:
                    continue
                ctx = node.summary or ""
                # Fold in object positions so "where is X" is answerable from
                # memory context too, not only from the camera frame.  Safety
                # notes ride along so the VLM answer can mention them.
                if node.spatial_data and node.spatial_data.objects:
                    objs = ", ".join(
                        f"{o.label}@{o.x:.1f},{o.y:.1f},{o.z:.1f}"
                        + (f" (safety: {o.safety_note})" if o.safety_note else "")
                        for o in node.spatial_data.objects)
                    ctx = f"{ctx} [{objs}]" if ctx else objs
                contexts.append(ctx)
                refs = node.image_refs or []
                image_paths.extend(refs)
                for i, ref in enumerate(refs):
                    stamp = node.frame_ts[i] if len(node.frame_ts) == len(refs) else None
                    sources.append(dict(node_id=node.node_id, source_ref=ref, frame_ts=stamp,
                                        observed_at=node.timestamp, description=ctx,
                                        origin=node.spatial_data.origin if node.spatial_data else None))
            if image_paths or contexts:
                try:
                    from .core.observe import vlm_answer_question
                    answer = await vlm_answer_question(
                        query, image_paths, contexts, image_store=_images, sent_images=sent,
                    )
                    if answer:
                        result["vlm_answer"] = answer
                except Exception as e:
                    log.warning("API mem_search vlm_qa failed: %s: %s",
                                type(e).__name__, e)

            if not sent:
                note = "No historical image was submitted for visual QA"
            elif not result.get("vlm_answer"):
                note = "Images were submitted for visual QA, but it returned no answer"

        log.info("API mem_search: query=%r domain=%s top_k=%d → %d results",
                 query[:80], domain, top_k, len(result["results"]))
        return await finish(String(data=_compact_mem_search_text(result)), note)

    @_memory_svc.on_init
    def _on_init(cfg):
        _ = cfg
        global _indices_initialized
        _validate_model_config()
        if not _DISABLE_PLAN_MEMORY:
            _verification.start()
        log.info("on_init: MEMORY_DIR=%s initialized=%s", MEMORY_DIR, _indices_initialized)

        # Idempotent guard: only rebuild indices once per process lifetime.
        # Subsequent chat sessions trigger on_init again, but the in-memory
        # indices (_tags, _vectors) already contain all data written by
        # previous remember calls. Rebuilding from _graph would destroy
        # concurrent writes (clear-then-rebuild is not atomic).
        if _indices_initialized:
            log.info("on_init: indices already initialized (%d nodes), skipping rebuild",
                     _tags.count())
            return Ok()

        try:
            nodes = [_graph.get_node(nid) for nid in _graph.all_ids()]
            nodes = [n for n in nodes if n is not None]
            _tags.rebuild(nodes)
            vec_triples = [(n.node_id, n.embedding, n.summary) for n in nodes]
            _vectors.rebuild(vec_triples)

            # MilvusLite is persistent; re-embedding every node on each restart
            # costs translate+embed per node (minutes for a flooded scene) and
            # appends duplicate rows.  Only rebuild from cached embeddings
            # (fast path); with none cached, skip rather than burn minutes.
            n_scene = n_plan = 0
            have_emb = any(n.embedding for n in nodes)
            if _milvus.count() == 0 and have_emb:
                n_scene = _graph.rebuild_milvus()
                n_plan = _ptdl.rebuild_milvus()
                log.info("on_init: milvus empty — rebuilt %d scene + %d plan from cached embeddings",
                         n_scene, n_plan)
            elif _milvus.count() == 0:
                log.info("on_init: milvus empty and no cached embeddings — skipping re-embed "
                         "(vector route disabled until nodes are re-embedded)")
            else:
                log.info("on_init: milvus already populated (%d rows), skipping re-embed",
                         _milvus.count())
            _indices_initialized = True
            log.info("on_init: indices rebuilt for %d nodes; milvus=%d scene + %d plan",
                     len(nodes), n_scene, n_plan)
        except Exception as e:
            log.warning("on_init: index rebuild failed (empty store?): %s: %s",
                        type(e).__name__, e)
        return Ok()


    @_memory_svc.on_shutdown
    def _on_shutdown():
        _verification.stop()
        return Ok()


# ── 5. Entrypoint ───────────────────────────────────────────────────────

def main() -> int:
    """Run the MCP server (requires robonix_api)."""
    if not _MCP_AVAILABLE:
        log.error("robonix_api not available — cannot start MCP server")
        return 1

    _log_environment()
    log.info("memory_dir = %s", MEMORY_DIR)
    log.info("backend: GraphStore(%d nodes), embedding=%s (enabled=%s)",
             _graph.count(),
             _vectors._config.model_name if _ENABLE_EMBEDDING else "disabled",
             _ENABLE_EMBEDDING)
    # Standalone start (rbnx boot drives on_init via CMD_INIT; running this
    # process directly does not), so rebuild the in-memory indices here.  The
    # rebuild is idempotent and cheap (tag/keyword/timeline only; Milvus is
    # skipped when there are no cached embeddings).
    _on_init(None)
    # ── Scene Hook HTTP endpoint (raw, no MCP session needed) ─────
    _start_scene_hook_server()

    log.info("scribe_mem service ready; entering memory_svc.run()")
    _memory_svc.run()
    return 0


_scene_hook_started = False

def _start_scene_hook_server() -> None:
    """Start a tiny HTTP server on port 37798 for Scene Hook direct POST.

    FastMCP's Streamable HTTP transport requires SSE session negotiation
    which is too complex for a simple service-to-service Hook.  This
    endpoint accepts raw JSON POST directly — no MCP protocol overhead.

    Idempotent: safe to call multiple times (e.g. module-level + main()).
    """
    global _scene_hook_started
    if _scene_hook_started:
        return
    _scene_hook_started = True

    import json as _json
    import threading
    from http.server import HTTPServer, BaseHTTPRequestHandler

    class _HookHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            t0 = time.time()
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""

            # ── /reset — clear all memory ───────────────────────────
            if self.path == "/reset":
                try:
                    count_before = _graph.count()
                    _reset_memory_state()
                    log.info("scene_hook.http: /reset — cleared %d nodes → 0",
                             count_before)
                    self._reply(200, {"ok": True, "message": f"Reset complete: "
                                     f"cleared {count_before} nodes"})
                except Exception as e:
                    log.warning("scene_hook.http: /reset error: %s: %s", type(e).__name__, e)
                    self._reply(500, {"error": str(e)})
                return

            try:
                data = _json.loads(body)
            except Exception:
                log.warning("scene_hook.http: bad JSON body (%d bytes)", len(body))
                self._reply(400, {"error": "invalid json"})
                return

            kv = data.get("kv") if isinstance(data.get("kv"), dict) else {}

            # ── VLMObserver special ops ─────────────────────────────
            # These bypass the normal remember pipeline — they operate on
            # existing nodes rather than creating new ones.

            # link_to_existing: add edge parent_node_id → link_to_existing
            link_target = kv.get("link_to_existing")
            if link_target is not None:
                try:
                    parent_nid = data.get("parent_node_id")
                    if parent_nid is not None:
                        _graph.add_edge(int(parent_nid), int(link_target))
                        log.info("scene_hook.http: link_to_existing: %d → %d",
                                 int(parent_nid), int(link_target))
                        self._reply(200, {"node_id": int(link_target)})
                    else:
                        self._reply(400, {"error": "link_to_existing requires parent_node_id"})
                except Exception as e:
                    log.warning("scene_hook.http: link_to_existing failed: %s", e)
                    self._reply(500, {"error": str(e)})
                return

            # append_image_ref: append image to an existing node
            if kv.get("append_image_ref"):
                try:
                    existing_nid = data.get("parent_node_id")
                    if existing_nid is not None:
                        nid = int(existing_nid)
                        node = _graph.get_node(nid)
                        if node is not None:
                            now = time.time_ns()
                            # Photographic-memory time gate (design §5): within
                            # the shot interval the same object+position is the
                            # SAME shot → skip; past it → reuse node + append.
                            if now - node.timestamp <= SHOT_MIN_INTERVAL_NS:
                                self._reply(200, {"node_id": nid, "skipped": True})
                                return
                            img_b64 = data.get("image_base64", "")
                            if img_b64 and _images is not None:
                                import base64 as _b64
                                img_bytes = _b64.b64decode(img_b64)
                                _images.save(nid, img_bytes)
                                node.image_refs = _images.list(nid)
                                node.frame_ts = list(node.frame_ts) + [now]
                            node.timestamp = now
                            _graph.update_node(nid, node)
                            log.info("scene_hook.http: append_image_ref → node %d (%d images)",
                                     nid, len(node.image_refs))
                            self._reply(200, {"node_id": nid})
                        else:
                            self._reply(404, {"error": f"node {nid} not found"})
                    else:
                        self._reply(400, {"error": "append_image_ref requires parent_node_id"})
                except Exception as e:
                    log.warning("scene_hook.http: append_image_ref failed: %s", e)
                    self._reply(500, {"error": str(e)})
                return

            has_img = "yes" if data.get("image_base64") else "no"
            n_objs = len(data.get("spatial", {}).get("objects", []))
            b64_len = len(data.get("image_base64", ""))
            log.info("scene_hook.http: received — has_image=%s objects=%d b64len=%d body=%dB",
                     has_img, n_objs, b64_len, length)

            # Run the remember pipeline synchronously in this thread.
            import asyncio as _asyncio
            try:
                lr = LogRecord.from_dict(data.get("log_record", {}))
                spatial = None
                if data.get("spatial"):
                    spatial = SpatialContext.from_dict(data["spatial"])

                # ── dataset-spec fields (camera_params/time_range/depth) ──
                camera_params = None
                if data.get("camera_params"):
                    camera_params = CameraParams.from_dict(data["camera_params"])
                time_range = None
                if data.get("time_range"):
                    tr = data["time_range"]
                    time_range = TimeRange(
                        start_ts=int(tr.get("start_ts", 0)),
                        end_ts=int(tr.get("end_ts", 0)),
                    )

                # ── dedup: reuse existing node for same object+position ──
                existing_nid = _find_existing_node(spatial, data.get("image_base64", ""))
                if existing_nid is not None:
                    log.info("scene_hook.http: dedup → appending to node %d", existing_nid)
                    self._reply(200, {"node_id": existing_nid})
                    return

                req = RememberRequest(
                    session_id=data.get("session_id", "scene-hook"),
                    plan_id=data.get("plan_id", "scene-hook"),
                    log_record=lr,
                    spatial=spatial,
                    parent_node_id=data.get("parent_node_id"),
                    image_base64=data.get("image_base64", ""),
                    depth_base64=data.get("depth_base64", ""),
                    camera_params=camera_params,
                    time_range=time_range,
                    kv=data.get("kv") if isinstance(data.get("kv"), dict) else {},
                )
                t_pipe = time.time()
                resp = _asyncio.run(_remember_pipe.execute(req))
                pipe_ms = (time.time() - t_pipe) * 1000
                total_ms = (time.time() - t0) * 1000
                log.info("scene_hook.http: → node %d (pipe %dms, total %dms)",
                         resp.node_id, round(pipe_ms), round(total_ms))
                self._reply(200, {"node_id": resp.node_id})
            except Exception as e:
                total_ms = (time.time() - t0) * 1000
                log.warning("scene_hook.http: ! pipeline error after %dms: %s: %s",
                           round(total_ms), type(e).__name__, e)
                self._reply(500, {"error": str(e)})

        def _reply(self, code, obj):
            body = _json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            log.debug("scene_hook: %s", fmt % args)

    def _find_existing_node(spatial, img_b64: str):
        """Check whether a node for the same object+position already exists.

        Returns the existing node_id, or None.  Dedup key: first object's
        (label, x_grid, y_grid) at 1.0 m resolution.

        Photographic-memory time gate (design §5): a match within
        ``SHOT_MIN_INTERVAL_S`` of the node's latest shot is the same shot
        and is skipped (no append, no update).  Past that window the node is
        reused — the new image is appended and ``timestamp`` / ``frame_ts`` /
        ``version`` are refreshed.
        """
        if spatial is None or not spatial.objects:
            return None
        obj = spatial.objects[0]
        gx = round(float(obj.x))
        gy = round(float(obj.y))
        key = f"{obj.label}@{gx},{gy}"
        now = time.time_ns()
        # Search existing nodes for the same grid key.
        for nid in _graph.all_ids():
            node = _graph.get_node(nid)
            if node is None or node.spatial_data is None:
                continue
            if not node.spatial_data.objects:
                continue
            no = node.spatial_data.objects[0]
            ngx = round(float(no.x))
            ngy = round(float(no.y))
            nkey = f"{no.label}@{ngx},{ngy}"
            if nkey == key:
                # Within the gate → same shot, skip (no append / update).
                if now - node.timestamp <= SHOT_MIN_INTERVAL_NS:
                    log.info("scene_hook.dedup: node %d within shot gate — skipping", nid)
                    return nid
                # Past the gate → reuse node, append image, refresh shot time.
                if img_b64 and _images is not None:
                    import base64 as _b64
                    try:
                        img_bytes = _b64.b64decode(img_b64)
                        _images.save(nid, img_bytes)
                        node.image_refs = _images.list(nid)
                        node.frame_ts = list(node.frame_ts) + [now]
                        log.info("scene_hook.dedup: appended image to node %d (%d total)",
                                 nid, len(node.image_refs))
                    except Exception as e:
                        log.warning("scene_hook.dedup: image append failed: %s", e)
                node.timestamp = now
                _graph.update_node(nid, node)
                return nid
        return None

    port = int(os.environ.get("SCENE_HOOK_PORT", "37798"))
    try:
        server = HTTPServer(("0.0.0.0", port), _HookHandler)
    except OSError as e:
        # A stale sibling process (e.g. one killed without cleanup) can still
        # hold this port. The Hook endpoint is a best-effort side channel, not
        # part of the MCP capability surface (remember/hybrid_search/promote)
        # — losing it must not crash the whole service.
        log.warning("scene_hook: could not bind 0.0.0.0:%d (%s); "
                    "Scene Hook POST endpoint disabled for this run", port, e)
        return
    thread = threading.Thread(target=server.serve_forever, name="scene-hook", daemon=True)
    thread.start()
    log.info("scene_hook: HTTP endpoint on 0.0.0.0:%d", port)


# Start at module level so it works regardless of whether the process
# enters through main() or robonix_api.Service.run().
_start_scene_hook_server()

if __name__ == "__main__":
    sys.exit(main())
