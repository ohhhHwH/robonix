"""Ordered RTDL trees and final evidence for each Pilot task execution.

Pilot submits rounds under (session_id, task_id) and seals the record with its
final reply. The verification worker updates that same record. Legacy callers
of add() continue to merge rounds by question and plan ID.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import _locked

log = logging.getLogger("scribe_mem")

_DEFAULT_PTDL_PATH = str(
    Path(__file__).resolve().parent.parent.parent / "memory" / "ptdl_store.json"
)


class PtdlStore:
    """Store task executions in MongoDB plan_tasks and a local JSON snapshot."""

    def __init__(self, path: str = "", *, mongo=None, milvus=None, embedder=None):
        self._path = Path(path) if path else Path(_DEFAULT_PTDL_PATH)
        self._entries: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._mongo = mongo
        self._milvus = milvus
        self._embedder = embedder
        self._load()

    # ── Public API ────────────────────────────────────────────────────

    @property
    def path(self) -> str:
        return str(self._path)

    @_locked
    def add(
        self,
        query: str,
        description: str,
        steps: List[str],
        plan_count: int = 1,
        canceled_count: int = 0,
        rtdl_plan: Optional[str] = None,
        raw_rtdl: Optional[str] = None,
        plan_id: Optional[str] = None,
    ) -> None:
        """Upsert a plan record keyed on ``query`` (root) + ``plan_id`` (child).

        One user question maps to exactly one root record; each successful
        planning round is a child sub-plan carrying its own ``rtdl_plan`` /
        ``raw_rtdl`` / ``steps``.

        Three call shapes:

        - ``plan_id`` given (Pilot's per-round immediate save) — upsert the
          child sub-plan keyed by ``plan_id``: same round merges steps (union,
          re-numbered), refreshes ``rtdl_plan``/``raw_rtdl`` (last-non-null)
          and its ``status``.
        - ``plan_id`` None + empty ``steps`` (Pilot's end-of-turn rollup) —
          finalize the root: refresh the summary ``description`` only; children
          and derived counts are left intact.
        - ``plan_id`` None + non-empty ``steps`` (legacy ``remember`` shortcut /
          direct callers) — upsert a single anonymous ``"legacy"`` sub-plan.
        """
        existing = self._find_exact(query)
        if existing is None:
            entry: Dict[str, Any] = {
                "query": query,
                "description": "",
                "plans": [],
                "timestamp_ns": time.time_ns(),
                "plan_count": 0,
                "canceled_count": 0,
            }
            self._entries.append(entry)
            existing = entry
        else:
            self._migrate_flat(existing)

        if plan_id is not None:
            self._upsert_plan(
                existing,
                str(plan_id),
                description,
                steps,
                rtdl_plan,
                raw_rtdl,
                canceled_count,
            )
        elif steps:
            # Legacy anonymous sub-plan (no plan_id supplied by caller).
            self._upsert_plan(
                existing,
                "legacy",
                description,
                steps,
                rtdl_plan,
                raw_rtdl,
                canceled_count,
            )
        else:
            # Rollup finalize: refresh the root summary only.
            existing["description"] = _pick_description(
                existing.get("description", ""), description
            )
            existing["timestamp_ns"] = time.time_ns()

        self._recompute_counts(existing)
        self._save()
        self._sync_milvus(existing)
        n_plans = len(existing.get("plans", []))
        log.info(
            "ptdl_store: saved plan \"%s\" (%d sub-plan(s))", query, n_plans
        )

    def _upsert_plan(
        self,
        entry: Dict[str, Any],
        plan_id: str,
        description: str,
        steps: List[str],
        rtdl_plan: Optional[str],
        raw_rtdl: Optional[str],
        canceled_count: int,
    ) -> None:
        """Upsert one child sub-plan into *entry*, keyed by *plan_id*."""
        status = _status_of(description, canceled_count)
        plans: List[Dict[str, Any]] = entry.setdefault("plans", [])
        for plan in plans:
            if str(plan.get("plan_id", "")) == plan_id:
                plan["steps"] = _merge_steps(plan.get("steps", []), steps)
                plan["description"] = _pick_description(
                    plan.get("description", ""), description
                )
                if rtdl_plan is not None:
                    plan["rtdl_plan"] = rtdl_plan
                if raw_rtdl is not None:
                    plan["raw_rtdl"] = raw_rtdl
                plan["status"] = status
                plan["timestamp_ns"] = time.time_ns()
                return

        child: Dict[str, Any] = {
            "plan_id": plan_id,
            "status": status,
            "description": description,
            "steps": list(steps),
            "timestamp_ns": time.time_ns(),
        }
        if rtdl_plan is not None:
            child["rtdl_plan"] = rtdl_plan
        if raw_rtdl is not None:
            child["raw_rtdl"] = raw_rtdl
        plans.append(child)

    def _migrate_flat(self, entry: Dict[str, Any]) -> None:
        """Upgrade a pre-tree flat record in place into a one-child tree."""
        if "plans" in entry:
            return
        steps = entry.pop("steps", []) or []
        rtdl_plan = entry.pop("rtdl_plan", None)
        raw_rtdl = entry.pop("raw_rtdl", None)
        description = entry.get("description", "")
        child: Dict[str, Any] = {
            "plan_id": "legacy",
            "status": "success",
            "description": description,
            "steps": steps,
            "timestamp_ns": entry.get("timestamp_ns", time.time_ns()),
        }
        if rtdl_plan is not None:
            child["rtdl_plan"] = rtdl_plan
        if raw_rtdl is not None:
            child["raw_rtdl"] = raw_rtdl
        entry["plans"] = [child]

    def _recompute_counts(self, entry: Dict[str, Any]) -> None:
        plans = entry.get("plans", [])
        entry["plan_count"] = sum(1 for p in plans if p.get("status") == "success")
        entry["canceled_count"] = sum(1 for p in plans if p.get("status") == "canceled")

    def _find_exact(self, query: str) -> Optional[Dict[str, Any]]:
        """Return the record whose ``query`` equals *query* field-by-field,
        or ``None`` when no identical question has been saved yet."""
        q = (query or "").strip()
        for entry in self._entries:
            if not entry.get("execution_id") and (entry.get("query") or "").strip() == q:
                return entry
        return None

    @_locked
    def list_all(self) -> List[Dict[str, Any]]:
        """Return all saved plan records (most recent last)."""
        return list(self._entries)

    @_locked
    def search(self, query: str, top_k: int = 5, *, replay_only: bool = False) -> List[Dict[str, Any]]:
        """Keyword-match plans against *query* and return the top *top_k*.

        A field-by-field identical question ("same-question detection") always
        leads the results — it is the definitive cached answer for a repeated
        request. The remaining slots are filled by fuzzy scoring:
        1. Substring containment — query appears as-is in plan text (high boost)
        2. Token overlap — whitespace-split BOW overlap (works for English)
        3. Character bigram overlap — CJK-friendly fallback

        No embedding model is required.
        """
        if not query or not self._entries:
            return []

        entries = [e for e in self._entries if not replay_only or
                   (e.get("execution_id") and e.get("goal_status") == "achieved" and e.get("plans"))]
        q = query.strip()
        exact = sorted((e for e in entries if e["query"].strip() == q),
                       key=lambda e: e.get("timestamp_ns", 0), reverse=True)
        rest = [e for e in entries if e["query"].strip() != q]
        return exact[:top_k] + self._fuzzy_search(query, rest, max(0, top_k - len(exact)))

    @_locked
    def search_by_time(
        self,
        start_ts: int = 0,
        end_ts: int = 0,
        top_k: int = 0,
    ) -> List[Dict[str, Any]]:
        """Return task records whose ``timestamp_ns`` falls in
        ``[start_ts, end_ts]``, most-recent-first.

        ``end_ts=0`` means no upper bound (the current time).  ``top_k=0``
        returns every match.
        """
        if end_ts <= 0:
            end_ts = time.time_ns()
        matched = [
            e for e in self._entries
            if start_ts <= int(e.get("timestamp_ns") or 0) <= end_ts
        ]
        matched.sort(key=lambda e: int(e.get("timestamp_ns") or 0), reverse=True)
        if top_k and top_k > 0:
            matched = matched[:top_k]
        return matched

    def _fuzzy_search(
        self, query: str, entries: List[Dict[str, Any]], top_k: int
    ) -> List[Dict[str, Any]]:
        query_lower = query.lower()
        scored: List[tuple[float, Dict[str, Any]]] = []
        for entry in entries:
            text = _entry_text(entry).lower()

            score = 0.0

            # 1. Substring match (strongest signal)
            if query_lower in text:
                score += 2.0

            # 2. Token overlap (whitespace-split, works for English)
            q_tokens = set(query_lower.split())
            t_tokens = set(text.split())
            overlap = len(q_tokens & t_tokens)
            score += overlap / (len(q_tokens) + 1.0)

            # 3. Character bigram overlap (CJK-friendly)
            q_bigrams = _char_bigrams(query_lower)
            t_bigrams = _char_bigrams(text)
            if q_bigrams:
                bg_overlap = len(q_bigrams & t_bigrams)
                score += bg_overlap / (len(q_bigrams) + 1.0)

            if score > 0.0:
                scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    @_locked
    def remove(self, query: str) -> bool:
        """Remove the first entry whose query matches exactly. Returns True
        if an entry was removed."""
        for i, entry in enumerate(self._entries):
            if entry.get("query") == query:
                self._entries.pop(i)
                self._save()
                self._delete_backends(query, entry.get("execution_id", ""))
                return True
        return False

    def count(self) -> int:
        return len(self._entries)

    # ── Internal ──────────────────────────────────────────────────────

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = self._path.read_text(encoding="utf-8")
                self._entries = json.loads(raw) if raw.strip() else []
            except (json.JSONDecodeError, OSError) as e:
                log.warning("ptdl_store: failed to load %s: %s", self._path, e)
                self._entries = []

        if self._mongo is not None and self._mongo.available:
            mongo_plans = self._mongo.all_plans()
            if mongo_plans:
                self._entries = mongo_plans
            else:
                # One-time backfill: JSON history → Mongo.
                for entry in self._entries:
                    self._mongo.upsert_plan(entry)

    def _write_json(self, entries) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(self._path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)
        os.replace(tmp, str(self._path))

    def _save(self) -> None:
        self._write_json(self._entries)
        if self._mongo is not None and self._mongo.available:
            for entry in self._entries:
                self._mongo.upsert_plan(entry)

    # ── Milvus sync ────────────────────────────────────────────────────

    @staticmethod
    def _doc_id(query: str) -> str:
        return hashlib.sha1((query or "").strip().encode("utf-8")).hexdigest()

    @staticmethod
    def execution_key(session_id: str, task_id: str) -> str:
        identity = json.dumps([session_id, task_id], ensure_ascii=False)
        return "exec-" + hashlib.sha1(identity.encode("utf-8")).hexdigest()

    @_locked
    def record_execution(self, session_id, task_id, query, plans, final_text=None, **fields):
        key = self.execution_key(session_id, task_id)
        previous = self.get_by_query_key(key)
        if previous and "final_text" in previous:
            return previous
        record = dict(previous or {}, execution_id=key, session_id=session_id,
                      task_id=task_id, query=query, timestamp_ns=time.time_ns())
        if final_text is None:
            children = {p["plan_id"]: p for p in record.get("plans", [])}
            children.update((p["plan_id"], p) for p in plans)
            record["plans"] = list(children.values())
        else:
            record.update(plans=plans, final_text=final_text, **fields)
            record.setdefault("verification_pending", False)
        record["description"] = " / ".join(p.get("description", "") for p in record["plans"])
        self._recompute_counts(record)
        self._commit_execution(record)
        return record

    @_locked
    def update_execution(self, record, **fields):
        # A reset or a newer write invalidates a worker's snapshot.
        if self.get_by_query_key(record["execution_id"]) is not record:
            return None
        updated = dict(record, **fields)
        self._commit_execution(updated)
        if updated.get("goal_status"):
            self._sync_milvus(updated)
        return updated

    def _commit_execution(self, record):
        key = record["execution_id"]
        entries = [e for e in self._entries if e.get("execution_id") != key]
        entries.append(record)
        mongo_ready = self._mongo is not None and self._mongo.available
        if mongo_ready:
            self._mongo.upsert_plan(record)
        try:
            self._write_json(entries)
        except OSError:
            if not mongo_ready:
                raise
            log.exception("plan saved in Mongo, could not update JSON snapshot")
        self._entries = entries

    @_locked
    def clear(self):
        if self._mongo is not None and self._mongo.available:
            self._mongo.clear_plans()
        self._write_json([])
        self._entries = []

    def _sync_milvus(self, entry: Dict[str, Any]) -> None:
        if self._milvus is None or not self._milvus.available:
            return
        if self._embedder is None:
            return
        query = entry.get("query", "")
        text = f"{query} {entry.get('description', '')}".strip()
        try:
            vec = self._embedder.encode(text)
        except Exception as e:  # noqa: BLE001
            log.warning("ptdl_store: embed for plan %r failed: %s", query, e)
            return
        if not vec:
            return
        self._milvus.upsert(
            entry.get("execution_id") or self._doc_id(query),
            vec,
            kind="plan",
            node_type="",
            timestamp=int(entry.get("timestamp_ns") or 0),
        )

    def _delete_backends(self, query: str, execution_id: str = "") -> None:
        if self._mongo is not None and self._mongo.available:
            if execution_id:
                self._mongo.delete_plan(query, execution_id)
            else:
                self._mongo.delete_plan(query)
        if self._milvus is not None and self._milvus.available:
            self._milvus.delete(execution_id or self._doc_id(query))

    @_locked
    def get_by_query_key(self, key: str) -> Optional[Dict[str, Any]]:
        """Resolve either an execution ID or a legacy question hash."""
        for entry in self._entries:
            if (entry.get("execution_id") or self._doc_id(entry.get("query", ""))) == key:
                return entry
        return None

    # ── Failure records ────────────────────────────────────────────────
    # Failures are the negative examples of plan memory.  Unlike ``add``
    # (which stores the whole RTDL tree under sha1(query)), a failure stores
    # only query + summary (no RTDL).  Its Milvus vector is embedded from the
    # bare query text and keyed on sha1(query) — the same key space as
    # successful plans — so ``vector_search`` resolves both together.

    def save_failure(
        self,
        execution_id: str,
        query: str,
        failure_summary: str,
        session_id: str = "",
        boot_id: str = "",
        timestamp_ns: int = 0,
    ) -> None:
        """Persist a failed plan (Mongo ``plan_failures`` + Milvus vector).

        Idempotent on ``execution_id``: re-saving the same id replaces the
        Mongo row and re-upserts the same sha1(query) Milvus vector.
        """
        if self._mongo is not None and self._mongo.available:
            self._mongo.save_failure(
                execution_id=execution_id,
                query=query,
                failure_summary=failure_summary,
                session_id=session_id,
                boot_id=boot_id,
                timestamp_ns=timestamp_ns,
            )
        self._sync_failure_milvus(query, timestamp_ns)

    def get_failure_by_key(self, key: str) -> Optional[Dict[str, Any]]:
        """Return the failure record whose ``sha1(query)`` equals *key*."""
        if self._mongo is not None and self._mongo.available:
            return self._mongo.get_failure_by_key(key)
        return None

    def all_failures(self) -> List[Dict[str, Any]]:
        """Return every saved failure record (Mongo ``plan_failures``)."""
        if self._mongo is not None and self._mongo.available:
            return self._mongo.all_failures()
        return []

    def _sync_failure_milvus(self, query: str, timestamp_ns: int) -> None:
        """Embed the bare query text and upsert a ``kind="plan_failure"`` row.

        The vector is the original question text only — no RTDL description —
        and the doc_id is sha1(query), matching the successful-plan key space.
        """
        if self._milvus is None or not self._milvus.available:
            return
        if self._embedder is None:
            return
        q = (query or "").strip()
        if not q:
            return
        try:
            vec = self._embedder.encode(q)
        except Exception as e:  # noqa: BLE001
            log.warning("ptdl_store: embed for failure %r failed: %s", q, e)
            return
        if not vec:
            return
        self._milvus.upsert(
            self._doc_id(q),
            vec,
            kind="plan_failure",
            node_type="",
            timestamp=int(timestamp_ns or 0),
        )

    def rebuild_milvus(self) -> int:
        """Re-upsert every plan into Milvus (on_init rebuild from Mongo)."""
        if self._milvus is None or not self._milvus.available:
            return 0
        for entry in self._entries:
            self._sync_milvus(entry)
        return len(self._entries)


def _entry_text(entry: Dict[str, Any]) -> str:
    """Flatten a tree record into a keyword-rich text block for fuzzy search."""
    parts = [entry.get("query", ""), entry.get("description", "")]
    for plan in entry.get("plans", []):
        parts.append(plan.get("description", ""))
        parts.extend(plan.get("steps", []))
    return " ".join(p for p in parts if p)


def _status_of(description: str, canceled_count: int) -> str:
    """Derive a child's status from its description / canceled flag."""
    if "(FAILED" in (description or ""):
        return "canceled" if canceled_count > 0 else "failed"
    return "success"


def _char_bigrams(s: str) -> set:
    """Extract character bigrams for CJK-friendly fuzzy matching."""
    stripped = "".join(c for c in s if c.isalnum())
    if len(stripped) < 2:
        return {stripped} if stripped else set()
    return {stripped[i:i + 2] for i in range(len(stripped) - 1)}


def _step_identity(step: str) -> str:
    """Strip the per-tree ``N. `` numbering so the same step reported by
    different planning rounds compares equal. Pilot numbers each round's
    steps from 1, so ``1. [navigate] …`` from one tree and ``5. [navigate]
    …`` from the merged rollup denote the same step."""
    s = (step or "").strip()
    if s and s[0].isdigit():
        dot = s.find(".")
        if dot != -1 and s[:dot].isdigit():
            return s[dot + 1:].strip()
    return s


def _merge_steps(existing: List[str], incoming: List[str]) -> List[str]:
    """Union *existing* and *incoming* steps, deduped by their un-numbered
    identity and re-numbered 1..N in first-seen order."""
    seen: Dict[str, None] = {}
    ordered: List[str] = []
    for step in list(existing) + list(incoming):
        ident = _step_identity(step)
        if not ident or ident in seen:
            continue
        seen[ident] = None
        ordered.append(ident)
    return [f"{i}. {ident}" for i, ident in enumerate(ordered, 1)]


def _pick_description(current: str, incoming: str) -> str:
    """Prefer the ``complete task …`` rollup summary; otherwise the newer
    non-empty value. Falls back to the current value when incoming is empty."""
    if incoming.startswith("complete task"):
        return incoming
    if current.startswith("complete task"):
        return current
    return incoming or current


# Module-level singleton, created on first import.
_ptdl_store: Optional[PtdlStore] = None


def get_ptdl_store(path: str = "", *, mongo=None, milvus=None, embedder=None) -> PtdlStore:
    global _ptdl_store
    if _ptdl_store is None:
        _ptdl_store = PtdlStore(path, mongo=mongo, milvus=milvus, embedder=embedder)
    return _ptdl_store


def _ptdl_store_reset() -> None:
    """Clear the module-level singleton (used by clean_start)."""
    global _ptdl_store
    _ptdl_store = None
