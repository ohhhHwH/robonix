# SPDX-License-Identifier: MulanPSL-2.0
"""Cross-language handoff schema invariants."""
import json
import tempfile
import unittest
from pathlib import Path

from task_verifier import schema


class PlanKeyTests(unittest.TestCase):
    def test_plan_key_matches_rust_vector(self):
        # Byte-identical to system/task-verification handoff::plan_key.
        self.assertEqual(
            schema.plan_key("boot-1", "sess-1", "p1"),
            "f6d81c21e462012652eae1fdb81fc4ff852c49e0d9626c4c3dfb5c6e2ce4ab3b",
        )
        self.assertEqual(
            schema.plan_key("boot", "sess", "plan-1"),
            "66a3fdfd9eff8ede24dbfbf2eb6eb5f349f96969d0d09932fc2b8b948aabfd20",
        )

    def test_plan_key_is_order_sensitive(self):
        a = schema.plan_key("boot", "sess", "plan-1")
        self.assertEqual(a, schema.plan_key("boot", "sess", "plan-1"))
        self.assertNotEqual(a, schema.plan_key("boot", "sess", "plan-2"))
        self.assertNotEqual(a, schema.plan_key("boot", "other", "plan-1"))
        self.assertNotEqual(a, schema.plan_key("other", "sess", "plan-1"))


class PathTests(unittest.TestCase):
    def test_plan_and_result_paths_follow_the_shared_layout(self):
        root = Path("/srv/robot/rbnx-boot/task-verification/boot-9")
        self.assertEqual(
            schema.plan_path(root, "boot-9", "sess-1", "p1"),
            root / "plans" / f"{schema.plan_key('boot-9', 'sess-1', 'p1')}.json",
        )
        self.assertEqual(
            schema.result_path(root, "exec-1"), root / "results" / "exec-1.json"
        )


class AtomicWriteTests(unittest.TestCase):
    def test_atomic_write_replaces_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "r.json"
            schema.atomic_write(path, {"schema_version": 1})
            self.assertEqual(json.loads(path.read_text())["schema_version"], 1)
            schema.atomic_write(path, {"schema_version": 2})
            self.assertEqual(json.loads(path.read_text())["schema_version"], 2)
            leftovers = [p for p in path.parent.iterdir() if ".tmp" in p.name]
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
