# SPDX-License-Identifier: MulanPSL-2.0
"""frame_is_usable: reject stale frames, time jumps, source switches."""
import unittest

from task_verifier.grabber import Frame, FrameWindow, frame_is_usable


def make_frame(**overrides):
    base = dict(
        provider_id="cam",
        clock_epoch=0,
        sequence=5,
        stamp_ns=200,
        received_mono_ns=500,
    )
    base.update(overrides)
    return Frame(message=object(), **base)


def make_window(**overrides):
    base = dict(
        camera_provider_id="cam",
        clock_epoch=0,
        sequence_at_close=4,
        capture_after_ns=100,
        deadline_mono_ns=1000,
    )
    base.update(overrides)
    return FrameWindow(**base)


class FrameIsUsableTests(unittest.TestCase):
    def test_accepts_a_new_frame_inside_the_window(self):
        self.assertTrue(frame_is_usable(make_frame(), make_window()))

    def test_rejects_each_violation(self):
        cases = [
            ("stale sequence", dict(sequence=4)),
            ("old source stamp", dict(stamp_ns=100)),
            ("wrong camera", dict(provider_id="other")),
            ("wrong generation", dict(clock_epoch=1)),
            ("past deadline", dict(received_mono_ns=1001)),
        ]
        for label, overrides in cases:
            with self.subTest(label):
                self.assertFalse(frame_is_usable(make_frame(**overrides), make_window()))


if __name__ == "__main__":
    unittest.main()
