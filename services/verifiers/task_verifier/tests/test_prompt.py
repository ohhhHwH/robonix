# SPDX-License-Identifier: MulanPSL-2.0
"""Strict verdict parsing: any structural/type mismatch must be rejected."""
import json
import unittest

from task_verifier.prompt import (
    parse_task_verdict,
    strict_object,
    verification_payload,
)


def verdict(**overrides):
    base = {
        "goal_status": "achieved",
        "used_image": True,
        "detail": "red cup on the tray",
        "failure_summary": "",
    }
    base.update(overrides)
    return json.dumps(base, ensure_ascii=False)


class ParseVerdictTests(unittest.TestCase):
    def test_accepts_a_valid_achieved_verdict(self):
        result = parse_task_verdict(verdict())
        self.assertEqual(result["goal_status"], "achieved")
        self.assertTrue(result["used_image"])

    def test_failed_requires_nonempty_summary(self):
        result = parse_task_verdict(
            verdict(goal_status="failed", failure_summary="red cup still out of tray")
        )
        self.assertEqual(result["goal_status"], "failed")
        self.assertEqual(result["failure_summary"], "red cup still out of tray")

    def test_rejects_each_invalid_shape(self):
        cases = [
            ("not json", "not json"),
            (verdict(extra="x"), "invalid verdict fields"),
            (verdict(goal_status="ok"), "invalid goal status"),
            (verdict(used_image="yes"), "invalid image flag"),
            (verdict(detail=""), "missing evidence detail"),
            (verdict(goal_status="failed", failure_summary=""), "invalid failure summary"),
            (verdict(goal_status="achieved", failure_summary="unexpected"), "invalid failure summary"),
        ]
        for content, _ in cases:
            with self.assertRaises(ValueError, msg=content):
                parse_task_verdict(content)

    def test_rejects_duplicate_keys(self):
        with self.assertRaises(ValueError):
            json.loads('{"goal_status": "achieved", "goal_status": "failed"}', object_pairs_hook=strict_object)


class PayloadTests(unittest.TestCase):
    def test_payload_carries_two_texts_and_one_image(self):
        payload = verification_payload("model-x", "bring the red cup", "done", b"\xff\xd8jpeg")
        user = payload["messages"][1]["content"]
        self.assertEqual(payload["model"], "model-x")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(user[0]["type"], "text")
        self.assertEqual(json.loads(user[0]["text"]), {"question": "bring the red cup", "answer": "done"})
        self.assertEqual(user[1]["type"], "image_url")
        self.assertTrue(user[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
