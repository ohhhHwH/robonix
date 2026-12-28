# SPDX-License-Identifier: MulanPSL-2.0
import json
import queue
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Msg
from unittest import TestCase
from unittest.mock import patch

import yaml
from robonix_record.cli import _preflight
from robonix_record.dataset import Dataset, read_window
from robonix_record.discovery import Binding
from robonix_record.streams import Recorder


def binding(name, **kwargs):
    return Binding(name.replace("/", "_"), "device", f"robonix/primitive/{name}",
                   "generation-1", "ros2", **kwargs)


def header(ns):
    return Msg(stamp=Msg(sec=0, nanosec=ns), frame_id="sensor")


class Channel:
    endpoint = "/test"

    def __init__(self):
        self.messages = queue.Queue()
        self.subscribed = threading.Event()

    def subscribe(self, callback):
        self.callback = callback
        self.subscribed.set()

    def call(self, request, timeout):
        self.request = request
        self.subscribed.set()
        return iter(self.messages.get, None)

    def close(self):
        self.messages.put(None)


class RecordingTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "session"
        self.recorder = Recorder(self)
        self.addCleanup(self.recorder.stop_streams)

    def connect_channel(self, **kwargs):
        return Channel()

    def connect(self, *bindings):
        self.recorder.reconcile_streams(bindings, 30)
        channels = []
        for b in bindings:
            stream = self.recorder.streams[b.stream_id]
            # ROS subscription setup returns immediately. A gRPC reader stays in call().
            if b.transport == "ros2":
                stream.reader.join(timeout=3)
            else:
                self.assertTrue(self.grpc.subscribed.wait(timeout=3))
            self.assertTrue(stream.channel.subscribed.is_set())
            channels.append(stream.channel)
        return channels

    def start(self):
        self.dataset = Dataset(self.root, "robot", [])
        self.recorder.start(self.dataset, None)

    def finish(self):
        self.recorder.stop_streams()
        return self.dataset.finalize_session(self.recorder.stop_ns)

    def test_per_stream_limits_preserve_index_and_video_timing(self):
        rgb, imu = self.connect(binding("camera/rgb", options={"max_hz": 15}),
                                binding("imu/imu", options={"max_hz": 0.5}))
        frame = Msg(header=header(1), width=16, height=16, encoding="rgb8", step=48,
                    data=bytes(16 * 48), is_bigendian=False)
        rgb.callback(frame)
        self.start()
        for i in range(101):
            with patch("robonix_record.streams.time.monotonic_ns",
                       return_value=self.dataset.start_ns + i * 20_000_000):
                rgb.callback(frame)
                imu.callback(Msg(header=header(i), sequence=i))
        qc = self.finish()
        self.assertTrue(qc["complete"])
        rows = read_window(self.root, 0, 3_000_000_000)
        for sid, expected in (("camera_rgb", 31), ("imu_imu", 2)):
            stats = qc["streams"][sid]
            self.assertEqual(stats["received"], 101)
            self.assertEqual(stats["written"], expected)
            self.assertEqual(stats["rate_limited"], 101 - expected)
            self.assertEqual(stats["dropped"], 0)
            saved = [r for r in rows if r["stream_id"] == sid]
            self.assertEqual([int(r["sample_id"]) for r in saved], list(range(1, expected + 1)))
        video = [r for r in rows if r["stream_id"] == "camera_rgb"]
        self.assertEqual([int(r["video_pts_us"]) for r in video[:4]], [0, 80000, 140000, 200000])
        self.assertEqual([r["sequence"] for r in rows if r["stream_id"] == "imu_imu"], ["0", "100"])

    def test_skipped_sample_still_detects_sequence_gap(self):
        imu, = self.connect(binding("imu/imu", options={"max_hz": 1}))
        self.start()
        for i in (1, 3):
            with patch("robonix_record.streams.time.monotonic_ns", return_value=self.dataset.start_ns + i):
                imu.callback(Msg(sequence=i))
        qc = self.finish()
        self.assertFalse(qc["complete"])
        self.assertEqual(qc["problems"][0]["event"], "sequence_gap")
        self.assertEqual(qc["problems"][0]["elapsed_ns"], 3)

    def test_reconnect_does_not_reset_the_recording_window(self):
        b = binding("imu/imu", options={"max_hz": 0.5})
        old, = self.connect(b)
        self.start()
        old.callback(Msg(header=header(1)))
        new, = self.connect(replace(b, registration_id="new"))
        with patch("robonix_record.streams.time.monotonic_ns", return_value=self.dataset.start_ns + 10**9):
            new.callback(Msg(header=header(2)))
        with patch("robonix_record.streams.time.monotonic_ns", return_value=self.dataset.start_ns + 2 * 10**9):
            new.callback(Msg(header=header(3)))
        self.assertTrue(self.finish()["complete"])
        rows = read_window(self.root, 0, 3 * 10**9)
        self.assertEqual([(r["part_id"], r["source_ns"]) for r in rows], [("0", "1"), ("1", "3")])

    def test_skipped_reset_starts_a_new_part_at_next_saved_sample(self):
        imu, = self.connect(binding("imu/imu", options={"max_hz": 1}))
        self.start()
        for elapsed, stamp in [(0, 100), (5, 0), (10, 50), (3_000_000_000, 200)]:
            with patch("robonix_record.streams.time.monotonic_ns", return_value=self.dataset.start_ns + elapsed):
                imu.callback(Msg(header=header(stamp)))
        self.assertTrue(self.finish()["complete"])
        self.assertEqual([r["part_id"] for r in read_window(self.root, 0, 4_000_000_000)], ["0", "1"])

    def test_multirate_window_retains_all_samples_and_overlapping_audio(self):
        names = ("camera/rgb", "camera/depth", "lidar/lidar", "imu/imu",
                 "chassis/odom", "arm/joint_states", "audio/mic")
        channels = self.connect(*(binding(name) for name in names))
        pos = Msg(x=1, y=2, z=3)
        pose = Msg(position=pos, orientation=Msg(x=0, y=0, z=0, w=1))
        image = {"width": 1, "height": 1, "is_bigendian": False}
        messages = [
            Msg(**image, encoding="rgb8", data=b"abc", step=3),
            Msg(**image, encoding="16UC1", data=b"\x01\x02", step=2),
            Msg(ranges=[1.2], intensities=[], range_min=0.1, range_max=10.0, angle_min=0.0,
                angle_max=0.0, angle_increment=0.1, scan_time=0.1, time_increment=0.0),
            Msg(linear_acceleration=pos),
            Msg(child_frame_id="base_link", pose=Msg(pose=pose, covariance=[0] * 36),
                twist=Msg(twist=Msg(linear=pos, angular=pos), covariance=[0] * 36)),
            Msg(name=["j0"], position=[1.5], effort=[], velocity=[]),
            Msg(data=b"pcm", timestamp_ns=1, duration_s=0.02),
        ]
        self.start()
        rates = [6, 3, 2, 20, 10, 5, 10]
        for channel, count, template in zip(channels, rates, messages):
            for i in range(count):
                ns = i * 200_000_000 // count
                msg = Msg(**vars(template), header=header(ns))
                if hasattr(msg, "duration_s"):
                    msg.sequence = i
                with patch("robonix_record.streams.time.monotonic_ns", return_value=self.dataset.start_ns + ns):
                    channel.callback(msg)
        self.assertTrue(self.finish()["complete"])
        rows = read_window(self.root, 0, 200_000_000)
        self.assertEqual(len(rows), 56)
        for name, count in zip(names, rates):
            self.assertEqual(sum(row["stream_id"] == binding(name).stream_id for row in rows), count)
        rows = read_window(self.root, 5_000_000, 20_000_000)
        audio, = [row for row in rows if row["stream_id"] == "audio_mic"]
        self.assertEqual((audio["clip_start_ns"], audio["clip_end_ns"]), (5_000_000, 20_000_000))

    def test_preflight_retains_latched_calibration_only(self):
        rgb, calibration = self.connect(binding("camera/rgb"), binding("camera/intrinsics"))
        image = Msg(header=header(5), width=1, height=1, encoding="rgb8", step=3,
                    data=b"rgb", is_bigendian=False)
        rgb.callback(image)
        calibration.callback(Msg(header=header(1), width=1, height=1, k=list(range(9))))
        _preflight(self.recorder, 1, lambda: False)
        self.assertFalse(self.root.exists())
        self.start()
        rgb.callback(image)
        self.assertEqual(self.finish()["samples"], 2)
        row, = read_window(self.root, 1, 10**12)
        self.assertEqual(row["video_frame"], "0")
        self.assertEqual(row["video_pts_us"], "0")
        self.assertTrue(row["path"].endswith("/video.mp4"))
        self.assertTrue((self.root / row["intrinsics"]).is_file())
        self.assertTrue((self.root / row["path"]).is_file())
        with self.assertRaises(FileExistsError):
            Dataset(self.root, "robot", [])

    def test_video_parts_restart_their_timeline_after_clock_rollback(self):
        rgb, = self.connect(binding("camera/rgb"))
        self.start()
        for i, stamp in enumerate((500, 500, 100, 200)):
            with patch("robonix_record.streams.time.monotonic_ns",
                       return_value=self.dataset.start_ns + i * 20_000_000):
                rgb.callback(Msg(header=header(stamp), width=16, height=16, encoding="rgb8", step=48,
                                 data=bytes(16 * 48), is_bigendian=False))
        self.assertTrue(self.finish()["complete"])
        rows = read_window(self.root, 20_000_000, 60_000_000)
        self.assertEqual([(r["part_id"], r["video_frame"], r["video_pts_us"]) for r in rows],
                         [("0", "1", "20000"), ("1", "0", "0")])
        self.assertNotEqual(rows[0]["path"], rows[1]["path"])

    def test_video_finalization_error_prevents_publication(self):
        rgb, = self.connect(binding("camera/rgb"))
        self.start()
        rgb.callback(Msg(header=header(7), width=16, height=16, encoding="mono8",
                         step=16, data=bytes(256), is_bigendian=False))
        deadline = time.monotonic() + 2
        while self.recorder.pending and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(self.dataset.stats["camera_rgb"]["written"], 1)
        with patch("robonix_record.writers.av.open") as reopen:
            reopen.return_value.__enter__.return_value.streams.video = [Msg(frames=0)]
            self.assertFalse(self.finish()["complete"])
        self.assertFalse((self.root / "dataset_manifest.yaml").exists())
        self.assertIn("Video frame count", (self.root / "recording_events.jsonl").read_text())

    def test_clock_rollback_and_new_registration_separate_parts(self):
        b = binding("imu/imu", time_descriptor={"domain_id": "imu-clock"})
        old, = self.connect(b)
        self.start()
        for stamp in (500, 500, 200):
            old.callback(Msg(header=header(stamp)))
        new, = self.connect(replace(b, registration_id="generation-2"))
        old.callback(Msg(header=header(300)))
        new.callback(Msg(header=header(400)))
        self.assertTrue(self.finish()["complete"])
        rows = read_window(self.root, 0, 10**12)
        self.assertEqual([row["part_id"] for row in rows], ["0", "0", "1", "2"])
        self.assertEqual(len(read_window(self.root, 500, 501, domain_id="imu-clock")), 2)
        self.assertEqual(read_window(self.root, 0, 600, domain_id="wrong"), [])
        metadata = yaml.safe_load((self.root / "streams.yaml").read_text())
        self.assertEqual(metadata["streams"][b.stream_id][-1]["registration_id"], "generation-2")

    def test_required_queue_overflow_never_publishes_manifest(self):
        self.recorder.total_bytes = 1
        channel, = self.connect(binding("imu/imu", required=True))
        self.start()
        channel.callback(Msg(header=header(100)))
        self.assertTrue(self.recorder.failed.is_set())
        qc = self.finish()
        self.assertFalse(qc["complete"])
        self.assertEqual(qc["streams"]["imu_imu"]["dropped"], 1)
        self.assertFalse((self.root / "dataset_manifest.yaml").exists())
        with self.assertRaisesRegex(ValueError, "complete dataset"):
            read_window(self.root, 0, 10)

    def test_grpc_stop_unblocks_reader_and_keeps_clock_request(self):
        self.grpc = Channel()
        b = replace(binding("clock/watch_status", options={"domain_id": "clock-a"}), transport="grpc")
        with patch.object(self, "connect_channel", return_value=self.grpc):
            self.connect(b)
        self.assertEqual(self.grpc.request, {"schema_version": 1, "domain_id": "clock-a"})
        self.start()
        self.grpc.messages.put(Msg(status=Msg(domain_id="clock-a")))
        deadline = time.monotonic() + 2
        while not self.dataset.stats and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(self.finish()["complete"])
        row, = read_window(self.root, 0, 10**12)
        self.assertEqual(row["source_ns"], "")
        data = json.loads((self.root / row["path"]).read_text())
        self.assertEqual(data["data"]["status"]["domain_id"], "clock-a")

    def test_invalid_payload_is_visible_and_does_not_publish_manifest(self):
        channel, = self.connect(binding("camera/rgb", required=True))
        self.start()
        channel.callback(Msg(encoding="invalid"))
        self.assertFalse(self.finish()["complete"])
        self.assertIn("Invalid sample", (self.root / "recording_events.jsonl").read_text())
