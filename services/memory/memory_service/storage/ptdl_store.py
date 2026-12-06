"""PTDL Store — standalone JSON file for successful RTDL plans.

Separate from the main graph_store.json so that:
  - Plan history survives graph_store clean_start wipes
  - Plans are easily inspectable (human-readable JSON array)
  - No dependency on TagIndex / VectorStore / MCP round-trip

Format — a **tree**, one record per user question (the root) whose ordered
planning rounds (sub-plans) are its children:

  [
    {
      "query": "向后移动2m",
      "description": "complete task (2 step(s) across 2 planning round(s))",
      "plan_count": 2,          # successful sub-plans (derived)
      "canceled_count": 0,      # canceled sub-plans (derived)
      "execution_id": "…",      # unique key for one task execution
      "session_id": "…",
      "goal_status": "achieved",  # present on gated (verdict-committed) records
      "timestamp_ns": 1785600000000000000,
      "plans": [
        {
          "plan_id": "1",
          "status": "success",   # success | failed | canceled
          "description": "记录起点并开始旋转扫描",
          "steps": [
            "1. [mapping.map_get_pose] 读取当前位姿",
            "2. [tiago_camera.camera_snapshot] 拍摄初始图像"
          ],
          "rtdl_plan": "{\"plan_id\":\"1\",\"nodes\":[...]}",
          "raw_rtdl": "{\"op\":\"sequence\",...}",
          "timestamp_ns": 1785600000000000000
        },
        { "...": "second planning round (sub-plan #2)" }
      ]
    }
  ]

Each sub-plan carries its **own** ``rtdl_plan`` (the full RTDL Plan AST for
that round) and ``raw_rtdl`` (the raw LLM RTDL for that round), so the whole
per-round execution is preserved instead of flattened into one step list.

Two write paths share this store:

- **Immediate** (``add``) — the legacy path used when task verification is
  disabled: an upsert keyed on the exact ``query`` (the root) plus ``plan_id``
  (the child), with a synthesized ``execution_id = sha1(query)`` so old
  callers and JSON-only deployments keep working unchanged.

- **Gated** (``stage`` + ``apply_verdict``) — used when task verification is
  enabled: ``stage`` buffers each dispatched plan in ``_pending`` (invisible
  to ``list_all``/``search``/Milvus), and ``apply_verdict`` commits the whole
  execution atomically on ``achieved``, records a failure on ``failed``, or
  discards the staged group on ``unknown``/conflict.  Only a verdict opens the
  gate; the staged plans never reach the read view, the JSON file, Mongo, or
  Milvus before then.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("scribe_mem")

_DEFAULT_PTDL_PATH = str(
    Path(__file__).resolve().parent.parent.parent / "memory" / "ptdl_store.json"
)


def _locked(method):
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class PtdlStore:
    """Standalone JSON store for RTDL plan records (tree: query → sub-plans).

    MongoDB ``plan_tasks`` (``_id`` = execution_id) is authoritative when
    available; the JSON file is a graceful-degradation fallback.  Each commit
    also upserts a ``memory_vectors`` row (``kind="plan"``) so plans join
    ``vector_search`` (design doc §4/§5.1).  Failure records go to a separate
    Mongo collection (never the read view / JSON / Milvus-plan-index is
    bypassed; a failure vector IS written with ``kind="plan"`` per the locked
    decision).
    """

    def __init__(self, path: str = "", *, mongo=None, milvus=None, embedder=None):
        self._path = Path(path) if path else Path(_DEFAULT_PTDL_PATH)
        self._entries: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        # Gated writes awaiting a verdict: {(session_id, plan_id) -> staged}.
        self._pending: Dict[Tuple[str, str], Dict[str, Any]] = {}
        # execution_ids already consumed by apply_verdict (idempotence).
        self._applied_verdicts: set = set()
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
        """Immediate upsert of a plan record (non-gated / legacy path).

        Keyed on ``query`` (root) + ``plan_id`` (child); the root's
        ``execution_id`` is synthesized as ``sha1(query)`` because no real
        execution identity is available on this path.

        Three call shapes:

        - ``plan_id`` given (Pilot's per-round immediate save) — upsert the
          child sub-plan keyed by ``plan_id``.
        - ``plan_id`` None + empty ``steps`` (Pilot's end-of-turn rollup) —
          finalize the root summary only.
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
                "execution_id": self._doc_id(query),
            }
            self._entries.append(entry)
            existing = entry
        else:
            self._migrate_flat(existing)
            existing.setdefault("execution_id", self._doc_id(query))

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

    @_locked
    def stage(
        self,
        *,
        session_id: str,
        plan_id: str,
        query: str,
        description: str,
        steps: List[str],
        rtdl_plan: Optional[str] = None,
        raw_rtdl: Optional[str] = None,
        canceled_count: int = 0,
    ) -> None:
        """Buffer one dispatched plan awaiting its goal verdict (gated path).

        The staged plan is held in ``_pending`` only — it never reaches
        ``_entries``/``_save``/``_sync_milvus``, so retrieval and replay cannot
        see it until ``apply_verdict`` commits the whole execution.
        """
        key = self._pending_key(session_id, plan_id)
        item: Dict[str, Any] = {
            "session_id": session_id,
            "plan_id": str(plan_id),
            "query": query,
            "description": description,
            "steps": list(steps or []),
            "status": _status_of(description, canceled_count),
            "timestamp_ns": time.time_ns(),
        }
        if rtdl_plan is not None:
            item["rtdl_plan"] = rtdl_plan
        if raw_rtdl is not None:
            item["raw_rtdl"] = raw_rtdl
        self._pending[key] = item
        log.info("ptdl_store: staged plan session=%s plan_id=%s \"%s\"",
                 session_id, plan_id, query)

    @_locked
    def apply_verdict(
        self,
        *,
        execution_id: str,
        goal_status: str,
        session_id: str,
        plan_ids: List[str],
        question: str,
        failure_summary: str = "",
        task_id: str = "",
        boot_id: str = "",
    ) -> None:
        """Consume one goal verdict and close the gate for its execution.

        Idempotent per ``execution_id`` — a late/duplicate verdict cannot
        assemble a second record.

        - ``achieved`` with every ``plan_ids`` staged (dispatch order intact)
          → atomically commit the whole group.
        - ``failed`` → ``save_failure_once`` (original question + summary).
        - ``unknown`` / ``achieved``-but-incomplete (conflict) → discard the
          staged group and record nothing.
        """
        if execution_id in self._applied_verdicts:
            log.info("ptdl_store: verdict %s already applied — skipping",
                     execution_id)
            return

        keys = [self._pending_key(session_id, pid) for pid in plan_ids]
        staged: List[Dict[str, Any]] = []
        missing: List[str] = []
        for pid, key in zip(plan_ids, keys):
            item = self._pending.pop(key, None)
            if item is None:
                missing.append(pid)
            else:
                staged.append(item)

        if goal_status == "achieved" and not missing:
            self._commit_group(execution_id, session_id, question, staged,
                               task_id=task_id, boot_id=boot_id)
        elif goal_status == "failed":
            self._save_failure_once(
                execution_id, session_id, question, failure_summary,
                task_id=task_id, boot_id=boot_id,
            )
        else:
            log.info(
                "ptdl_store: verdict %s (%s) — discarding %d staged plan(s)"
                "%s", execution_id, goal_status, len(staged),
                f" (missing {missing})" if missing else "",
            )
        self._applied_verdicts.add(execution_id)

    def _commit_group(
        self,
        execution_id: str,
        session_id: str,
        question: str,
        staged: List[Dict[str, Any]],
        *,
        task_id: str,
        boot_id: str,
    ) -> None:
        """Assemble one root record from the staged group and persist it."""
        plans: List[Dict[str, Any]] = []
        for item in staged:
            child: Dict[str, Any] = {
                "plan_id": item["plan_id"],
                "status": item.get("status", "success"),
                "description": item.get("description", ""),
                "steps": list(item.get("steps", [])),
                "timestamp_ns": int(item.get("timestamp_ns") or 0),
            }
            if item.get("rtdl_plan") is not None:
                child["rtdl_plan"] = item["rtdl_plan"]
            if item.get("raw_rtdl") is not None:
                child["raw_rtdl"] = item["raw_rtdl"]
            plans.append(child)

        entry: Dict[str, Any] = {
            "query": question,
            "description": _rollup_description(plans),
            "plan_count": sum(1 for p in plans if p.get("status") == "success"),
            "canceled_count": sum(1 for p in plans if p.get("status") == "canceled"),
            "timestamp_ns": time.time_ns(),
            "execution_id": execution_id,
            "session_id": session_id,
            "goal_status": "achieved",
            "plans": plans,
        }
        if task_id:
            entry["task_id"] = task_id
        if boot_id:
            entry["boot_id"] = boot_id

        self._entries.append(entry)
        self._save()
        self._sync_milvus(entry)
        log.info("ptdl_store: committed execution %s (\"%s\", %d sub-plan(s))",
                 execution_id, question, len(plans))

    def _save_failure_once(
        self,
        execution_id: str,
        session_id: str,
        question: str,
        failure_summary: str,
        *,
        task_id: str,
        boot_id: str,
    ) -> None:
        """Record one failed task: original question + failure summary.

        Failure records are never replayed, so they go only to Mongo's failure
        collection and a ``kind="plan"`` Milvus vector (doc_id=execution_id,
        embedded over the question text alone), never into ``_entries``.
        """
        if self._mongo is not None and self._mongo.available:
            self._mongo.save_failure(
                execution_id,
                session_id=session_id,
                boot_id=boot_id,
                query=question,
                failure_summary=failure_summary,
                timestamp_ns=time.time_ns(),
            )
        if self._milvus is not None and self._milvus.available and self._embedder is not None:
            try:
                vec = self._embedder.encode(question)
            except Exception as e:  # noqa: BLE001
                log.warning("ptdl_store: embed for failure %r failed: %s",
                            question, e)
                vec = None
            if vec:
                self._milvus.upsert(
                    execution_id,
                    vec,
                    kind="plan",
                    node_type="",
                    timestamp=time.time_ns(),
                )
        log.info("ptdl_store: saved failure %s (\"%s\")", execution_id, question)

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
        """Return the best committed record for *query*, or ``None``.

        With execution_id keying a question may have several committed
        executions; replay prefers the most-recent ``achieved`` execution,
        falling back to the most recent when none is marked achieved.
        """
        q = (query or "").strip()
        matches = [e for e in self._entries if (e.get("query") or "").strip() == q]
        if not matches:
            return None
        achieved = [e for e in matches if e.get("goal_status") == "achieved"]
        pool = achieved or matches
        pool.sort(key=lambda e: int(e.get("timestamp_ns") or 0), reverse=True)
        return pool[0]

    @_locked
    def list_all(self) -> List[Dict[str, Any]]:
        """Return all committed plan records (most recent last)."""
        return list(self._entries)

    @_locked
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Keyword-match committed plans against *query*; top *top_k*.

        A field-by-field identical question ("same-question detection") always
        leads the results.  The remaining slots are filled by fuzzy scoring.
        No embedding model is required.
        """
        if not query or not self._entries:
            return []

        exact = self._find_exact(query)
        if exact is not None:
            rest = self._fuzzy_search(
                query, [e for e in self._entries if e is not exact], top_k - 1
            )
            return [exact] + rest
        return self._fuzzy_search(query, self._entries, top_k)

    @_locked
    def search_by_time(
        self,
        start_ts: int = 0,
        end_ts: int = 0,
        top_k: int = 0,
    ) -> List[Dict[str, Any]]:
        """Return committed task records in ``[start_ts, end_ts]``, newest first."""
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
        """Remove the first committed entry whose query matches exactly."""
        for i, entry in enumerate(self._entries):
            if entry.get("query") == query:
                self._entries.pop(i)
                self._save()
                self._delete_backends(entry)
                return True
        return False

    @_locked
    def count(self) -> int:
        return len(self._entries)

    # ── Internal ──────────────────────────────────────────────────────

    @staticmethod
    def _pending_key(session_id: str, plan_id: str) -> Tuple[str, str]:
        return (str(session_id), str(plan_id))

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = self._path.read_text(encoding="utf-8")
                self._entries = json.loads(raw) if raw.strip() else []
            except (json.JSONDecodeError, OSError) as e:
                log.warning("ptdl_store: failed to load %s: %s", self._path, e)
                self._entries = []

        # Backfill a synthesized execution_id for pre-execution_id records.
        for entry in self._entries:
            entry.setdefault("execution_id", self._doc_id(entry.get("query", "")))

        if self._mongo is not None and self._mongo.available:
            mongo_plans = self._mongo.all_plans()
            if mongo_plans:
                self._entries = mongo_plans
            else:
                # One-time backfill: JSON history → Mongo.
                for entry in self._entries:
                    self._mongo.upsert_plan(entry)

    def _replace_snapshot(self, new_entries: List[Dict[str, Any]]) -> None:
        """Atomically replace the JSON snapshot, then publish the read view.

        Stages a temp file, fsyncs it and ``os.replace``s it into place before
        ``self._entries`` is swapped — a reader can never observe a partial
        snapshot.  Callers hold ``self._lock``.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(self._path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(new_entries, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(self._path))
        self._entries = new_entries

    def _save(self) -> None:
        self._replace_snapshot(list(self._entries))

        if self._mongo is not None and self._mongo.available:
            for entry in self._entries:
                self._mongo.upsert_plan(entry)

    # ── Milvus sync ────────────────────────────────────────────────────

    @staticmethod
    def _doc_id(query: str) -> str:
        """Synthesized execution_id for legacy records: sha1(query)."""
        return hashlib.sha1((query or "").strip().encode("utf-8")).hexdigest()

    @staticmethod
    def _execution_id(entry: Dict[str, Any]) -> str:
        return entry.get("execution_id") or PtdlStore._doc_id(entry.get("query", ""))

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
            self._execution_id(entry),
            vec,
            kind="plan",
            node_type="",
            timestamp=int(entry.get("timestamp_ns") or 0),
        )

    def _delete_backends(self, entry: Dict[str, Any]) -> None:
        execution_id = self._execution_id(entry)
        if self._mongo is not None and self._mongo.available:
            self._mongo.delete_plan(entry.get("query", ""))
        if self._milvus is not None and self._milvus.available:
            self._milvus.delete(execution_id)

    @_locked
    def get_by_execution_id(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """Return the committed record whose ``execution_id`` equals *id*."""
        for entry in self._entries:
            if self._execution_id(entry) == execution_id:
                return entry
        return None

    def get_by_query_key(self, key: str) -> Optional[Dict[str, Any]]:
        """Backward-compat alias: the old sha1(query) key is now the
        synthesized execution_id, so this resolves by execution_id."""
        return self.get_by_execution_id(key)

    def rebuild_milvus(self) -> int:
        """Re-upsert every committed plan into Milvus (on_init rebuild)."""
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


def _rollup_description(plans: List[Dict[str, Any]]) -> str:
    """Root summary for a gated commit, matching the legacy rollup wording."""
    n_steps = sum(len(p.get("steps", [])) for p in plans)
    n_rounds = len(plans)
    return f"complete task ({n_steps} step(s) across {n_rounds} planning round(s))"


def _char_bigrams(s: str) -> set:
    """Extract character bigrams for CJK-friendly fuzzy matching."""
    stripped = "".join(c for c in s if c.isalnum())
    if len(stripped) < 2:
        return {stripped} if stripped else set()
    return {stripped[i:i + 2] for i in range(len(stripped) - 1)}


def _step_identity(step: str) -> str:
    """Strip the per-tree ``N. `` numbering so the same step reported by
    different planning rounds compares equal."""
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
