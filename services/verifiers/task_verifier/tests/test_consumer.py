# SPDX-License-Identifier: MulanPSL-2.0
"""Consumer gating: plans must reach a terminal state before the one-shot verify."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from task_verifier import schema
from task_verifier.consumer import (
    VerificationConsumer,
    plans_complete,
)


def request():
    return {
        "schema_version": 1,
        "boot_id": "boot-1",
        "session_id": "sess-1",
        "execution_id": "exec-1",
        "task_id": "T1",
        "plan_ids": ["p1", "p2"],
        "question": "bring the red cup",
        "final_text": "done",
        "camera_provider_id": "",
        "clock_domain": "",
        "finished_at_ms": 1,
        "frame_deadline_ms": 0,
    }


def write_plan(root, plan_id, complete=True, motion_finished=None, any_failed=False):
    path = schema.plan_path(root, "boot-1", "sess-1", plan_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema.atomic_write(
        path,
        {
            "schema_version": 1,
            "boot_id": "boot-1",
            "session_id": "sess-1",
            "plan_id": plan_id,
            "plan_complete": complete,
            "any_failed": any_failed,
            "motion_finished": motion_finished,
            "completed_at_ms": 1,
        },
    )


class PlansCompleteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_false_until_every_ordered_plan_complete(self):
        req = request()
        self.assertFalse(plans_complete(self.root, req))
        write_plan(self.root, "p1")
        self.assertFalse(plans_complete(self.root, req))
        write_plan(self.root, "p2")
        self.assertTrue(plans_complete(self.root, req))

    def test_incomplete_plan_blocks(self):
        req = request()
        write_plan(self.root, "p1", complete=True)
        write_plan(self.root, "p2", complete=False)
        self.assertFalse(plans_complete(self.root, req))


class ConsumerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    async def test_terminal_plan_without_motion_finished_still_verifies(self):
        write_plan(self.root, "p1", motion_finished=None)
        write_plan(self.root, "p2", motion_finished=None)
        captured = []

        async def capture():
            captured.append(True)
            return b"\xff\xd8", "cam:1"

        consumer = VerificationConsumer(
            self.root, SimpleNamespace(base_url="http://vlm", api_key="", model="m"),
            capture, timeout=1.0,
        )
        verdict = {"goal_status": "achieved", "used_image": True, "detail": "ok", "failure_summary": ""}
        with mock.patch(
            "task_verifier.consumer.verify_once", new=lambda *a, **k: _async_return(verdict)
        ):
            result = await consumer.verify_one(request())
        self.assertEqual(result["goal_status"], "achieved")
        self.assertTrue(result["model_called"])
        self.assertTrue(captured)

    async def test_failed_plan_still_verified(self):
        write_plan(self.root, "p1", motion_finished=None, any_failed=True)
        write_plan(self.root, "p2", motion_finished=None)

        async def capture():
            return b"\xff\xd8", "cam:1"

        consumer = VerificationConsumer(
            self.root, SimpleNamespace(base_url="http://vlm", api_key="", model="m"),
            capture, timeout=1.0,
        )
        verdict = {"goal_status": "failed", "used_image": True, "detail": "cup absent",
                   "failure_summary": "the cup is not on the tray"}
        with mock.patch(
            "task_verifier.consumer.verify_once", new=lambda *a, **k: _async_return(verdict)
        ):
            result = await consumer.verify_one(request())
        self.assertEqual(result["goal_status"], "failed")
        self.assertTrue(result["model_called"])

    async def test_missing_frame_records_unknown(self):
        write_plan(self.root, "p1", motion_finished=None)
        write_plan(self.root, "p2", motion_finished=None)

        async def capture():
            return None, ""

        consumer = VerificationConsumer(self.root, SimpleNamespace(), capture, timeout=1.0)
        result = await consumer.verify_one(request())
        self.assertEqual(result["goal_status"], "unknown")
        self.assertFalse(result["model_called"])

    async def test_one_shot_verify_writes_result(self):
        write_plan(self.root, "p1", motion_finished=None)
        write_plan(self.root, "p2", motion_finished=None)

        async def capture():
            return b"\xff\xd8", "cam:1"

        consumer = VerificationConsumer(
            self.root, SimpleNamespace(base_url="http://vlm", api_key="", model="m"),
            capture, timeout=1.0,
        )
        verdict = {"goal_status": "achieved", "used_image": True, "detail": "ok", "failure_summary": ""}
        with mock.patch(
            "task_verifier.consumer.verify_once", new=lambda *a, **k: _async_return(verdict)
        ):
            result = await consumer.verify_one(request())
        self.assertEqual(result["goal_status"], "achieved")
        self.assertTrue(result["model_called"])
        self.assertEqual(result["frame_source"], "cam:1")


async def _async_return(value):
    return value


if __name__ == "__main__":
    unittest.main()
