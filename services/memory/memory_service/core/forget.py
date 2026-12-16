# SPDX-License-Identifier: MulanPSL-2.0
"""Choose low-scoring graph observations after a capacity overflow."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .types import MemoryNode, NodeType

DAY = 86_400_000_000_000
RECENT = 30 * DAY
BATCH_SIZE = 512


@dataclass(frozen=True)
class ForgetPolicy:
    capacity: int = 12_000
    target: int = 11_500
    threshold: float = 0.40

    def __post_init__(self):
        if not 0 <= self.target <= self.capacity or self.capacity <= 0:
            raise ValueError("Expected 0 <= MEMGRAPH_FORGET_TARGET <= positive MEMGRAPH_CAPACITY")
        if not 0 <= self.threshold <= 1:
            raise ValueError("MEMGRAPH_FORGET_THRESHOLD must be between 0 and 1")

    @classmethod
    def load(cls, data_dir):
        # The catalog launcher forwards only an allowlist of environment
        # variables. A local policy file also works in that deployment.
        path = Path(data_dir) / "forget_policy.json"
        config = json.loads(path.read_text()) if path.exists() else {}
        if not isinstance(config, dict) or set(config) - {"capacity", "target", "threshold"}:
            raise ValueError(f"Unknown setting in {path}")
        capacity = int(str(os.getenv("MEMGRAPH_CAPACITY", config.get("capacity", cls.capacity))))
        target = config.get("target", min(capacity, cls.target))
        threshold = config.get("threshold", cls.threshold)
        return cls(capacity, int(str(os.getenv("MEMGRAPH_FORGET_TARGET", target))),
                   float(str(os.getenv("MEMGRAPH_FORGET_THRESHOLD", threshold))))


def _protected(node: MemoryNode, now: int) -> bool:
    if node.node_type in (NodeType.FIXED, NodeType.SKILL, NodeType.LESSON):
        return True
    if node.created_at <= 0 or max(node.created_at, node.timestamp) >= now - 7 * DAY:
        return True
    if node.last_access >= now - RECENT or (node.access_count and not node.last_access):
        return True
    if node.raw_log and node.raw_log.tag in ("safety", "safety_constraint", "skill_source"):
        return True
    if node.tags and node.tags.task_type in ("safety", "safety_constraint", "skill_source", "plan"):
        return True
    return bool(node.spatial_data and any(o.safety_note for o in node.spatial_data.objects))


def _duplicate_key(node: MemoryNode):
    # A generic summary like "chair" does not establish identity. Distinct
    # photos, object positions or versions must retain their full value.
    if not node.raw_log or node.image_refs or node.depth_refs or node.video_clip_refs:
        return None
    if not isinstance(node.raw_log.msg, str) or not node.raw_log.msg.strip():
        return None
    spatial = node.spatial_data
    if spatial and (not spatial.objects or any(not o.obj_id for o in spatial.objects)):
        return None
    return (node.node_type, node.raw_log.tag, node.raw_log.msg.strip(), node.summary,
            node.summary_zh, node.summary_en, repr(spatial))


def retention_score(node: MemoryNode, now: int, *, duplicate: bool = False) -> dict:
    age = 2 ** (-max(0, now - node.created_at) / (90 * DAY))
    recency = 2 ** (-max(0, now - node.last_access) / RECENT) if node.last_access else 0.0
    frequency = min(1.0, math.log1p(max(0, node.access_count)) / math.log(33))
    quality = node.tags.quality_score if node.tags else 0.5
    if not isinstance(quality, (int, float)) or not math.isfinite(quality):
        quality = 0.5
    quality = max(0.0, min(1.0, quality))
    unique = 0.1 if duplicate else 1.0
    score = 0.15 * age + 0.30 * recency + 0.30 * frequency + 0.15 * quality + 0.10 * unique
    return dict(node_id=node.node_id, score=score, age=age, recency=recency,
                frequency=frequency, quality=quality, uniqueness=unique)


def select_deletions(nodes, protected, policy, now):
    """Keep a full-value representative for each group of exact copies."""
    representatives = {}
    candidates = []
    for node in nodes:
        if any(not isinstance(v, int) or v < 0 for v in
               (node.created_at, node.timestamp, node.last_access, node.access_count)):
            continue
        keep = node.node_id in protected or _protected(node, now)
        key = _duplicate_key(node)
        if key is not None:
            rank = (keep, retention_score(node, now)["score"], node.last_access, node.created_at, node.node_id)
            if key not in representatives or rank > representatives[key]:
                representatives[key] = rank
        if not keep:
            candidates.append((node, key))

    ranked = []
    for node, key in candidates:
        duplicate = key is not None and representatives[key][-1] != node.node_id
        factors = retention_score(node, now, duplicate=duplicate)
        if factors["score"] < policy.threshold:
            ranked.append((factors["score"], node.last_access, node.created_at, node.node_id, factors))
    limit = min(BATCH_SIZE, max(0, len(nodes) - policy.target))
    return [row[-1] for row in sorted(ranked)[:limit]]
