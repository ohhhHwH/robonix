"""Temporary mem_search responses, scoped to one Pilot task or one executed plan."""

import json
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path


class SearchRecords:
    def __init__(self, plan_path):
        self.path = Path(plan_path).with_name("verification_searches.sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS searches (session TEXT, owner TEXT, at INTEGER, payload TEXT)")
            db.execute("CREATE INDEX IF NOT EXISTS search_owner ON searches(session, owner)")
            db.execute("CREATE TABLE IF NOT EXISTS closed (session TEXT, owner TEXT, at INTEGER, PRIMARY KEY(session, owner))")

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    @staticmethod
    def is_closed(db, session, owner):
        return db.execute("SELECT 1 FROM closed WHERE session=? AND owner=?", (session, owner)).fetchone()

    def record(self, scope, payload, started):
        session, call = scope.get("session_id"), scope.get("call_id")
        task, plan = scope.get("task_id"), scope.get("plan_id")
        if not all(isinstance(k, str) and k for k in (session, call, task or plan)):
            return
        message = scope.get("message_id")
        owner = "task:" + task if task else "plan:" + plan
        if isinstance(message, str) and message and task:
            # Pilot may refile a message after its safety lookup returns.
            owner = "message:" + message
            payload["message_id"] = message
        with self.transaction() as db:
            if not self.is_closed(db, session, owner):
                payload.update(call_id=call, plan_id=plan)
                db.execute("INSERT INTO searches VALUES (?, ?, ?, ?)",
                           (session, owner, started, json.dumps(payload, ensure_ascii=False)))

    @staticmethod
    def owners(task, plans, messages=()):
        scopes = ["plan:" + p for p in plans] + ["message:" + m for m in messages]
        return (["task:" + task] if task else []) + scopes

    @staticmethod
    def read(db, session, owners):
        rows = db.execute("SELECT payload FROM searches WHERE session=? AND owner IN "
                          "(SELECT value FROM json_each(?)) ORDER BY at, rowid",
                          (session, json.dumps(owners)))
        return (json.loads(row[0]) for row in rows)

    @staticmethod
    def close(db, session, owners):
        # A canceled leaf can finish its HTTP request after Pilot closes the task.
        db.executemany("INSERT OR REPLACE INTO closed VALUES (?, ?, ?)",
                       [(session, owner, time.time_ns()) for owner in owners])
        db.executemany("DELETE FROM searches WHERE session=? AND owner=?", [(session, o) for o in owners])

    def expire(self):
        cutoff = time.time_ns() - 24 * 3600 * 1_000_000_000
        with self.transaction() as db:
            db.execute("DELETE FROM searches WHERE (session, owner) IN "
                       "(SELECT session, owner FROM searches GROUP BY session, owner HAVING MAX(at) < ?)",
                       (cutoff,))
            db.execute("DELETE FROM closed WHERE at < ?", (cutoff,))

    def clear(self):
        with self.transaction() as db:
            db.execute("DELETE FROM searches")
            db.execute("DELETE FROM closed")
