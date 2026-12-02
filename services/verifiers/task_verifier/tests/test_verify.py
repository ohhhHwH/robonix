# SPDX-License-Identifier: MulanPSL-2.0
"""Result assembly and the one-shot VLM call."""
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from task_verifier import verify


def request(**overrides):
    base = {
        "schema_version": 1,
        "boot_id": "boot-1",
        "session_id": "sess-1",
        "execution_id": "exec-1",
        "task_id": "T1",
        "plan_ids": ["p1"],
        "question": "bring the red cup",
        "final_text": "done",
        "camera_provider_id": "cam",
        "clock_domain": "",
        "finished_at_ms": 1,
        "frame_deadline_ms": 0,
    }
    base.update(overrides)
    return base


class BuildResultTests(unittest.TestCase):
    def test_build_result_copies_identity_and_verdict(self):
        result = verify.build_result(
            request(),
            {"goal_status": "failed", "used_image": True, "detail": "d", "failure_summary": "f"},
            model_called=True,
            frame_source="cam:123",
        )
        self.assertEqual(result["execution_id"], "exec-1")
        self.assertEqual(result["task_id"], "T1")
        self.assertEqual(result["plan_ids"], ["p1"])
        self.assertEqual(result["goal_status"], "failed")
        self.assertTrue(result["model_called"])
        self.assertEqual(result["frame_source"], "cam:123")

    def test_unknown_result_has_empty_summary_and_no_frame(self):
        result = verify.unknown_result(request(), "no usable last frame")
        self.assertEqual(result["goal_status"], "unknown")
        self.assertEqual(result["failure_summary"], "")
        self.assertFalse(result["model_called"])
        self.assertEqual(result["frame_source"], "")


class _FakeResponse:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"finish_reason": "stop", "message": {"content": self._content}}]}


class _FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, *args, **kwargs):
        return _FakeResponse(self.response_content)


class VerifyOnceTests(unittest.IsolatedAsyncioTestCase):
    async def test_verify_once_parses_the_single_response(self):
        content = json.dumps(
            {"goal_status": "achieved", "used_image": True, "detail": "ok", "failure_summary": ""}
        )
        _FakeClient.response_content = content
        config = SimpleNamespace(base_url="http://vlm", api_key="", model="m")
        with mock.patch.object(verify.httpx, "AsyncClient", _FakeClient):
            verdict = await verify.verify_once(config, "q", "a", b"\xff\xd8", timeout=5.0)
        self.assertEqual(verdict["goal_status"], "achieved")
        self.assertTrue(verdict["used_image"])

    async def test_verify_once_rejects_bad_verdict(self):
        _FakeClient.response_content = '{"goal_status": "nope"}'
        config = SimpleNamespace(base_url="http://vlm", api_key="", model="m")
        with mock.patch.object(verify.httpx, "AsyncClient", _FakeClient):
            with self.assertRaises(ValueError):
                await verify.verify_once(config, "q", "a", b"\xff\xd8", timeout=5.0)


if __name__ == "__main__":
    unittest.main()
