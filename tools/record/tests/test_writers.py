# SPDX-License-Identifier: MulanPSL-2.0
import csv
import json
import struct
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace as Msg
from unittest import TestCase
from unittest.mock import patch

import av
import numpy as np
import yaml
from google.protobuf.field_mask_pb2 import FieldMask
from PIL import Image
from robonix_record.writers import select_writer, validate_sample

PREFIX = "robonix/primitive/"


class TestWriters(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.header = Msg(frame_id="sensor", stamp=Msg(sec=1, nanosec=25))

    def writer(self, name, **options):
        directory = self.root / name
        directory.mkdir(parents=True)
        writer = select_writer(PREFIX + name, directory, options)
        self.addCleanup(writer.finish_part)
        return writer

    def rows(self, path):
        with (self.root / path).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_bgra_padding_and_frame_index(self):
        msg = Msg(width=1, height=2, encoding="bgra8", data=bytes(range(12)),
                  is_bigendian=0, step=6, header=self.header)
        writer = self.writer("camera/rgb", rgb_format="png")
        item = writer.write_sample(msg, 123, 1_000_000_003)
        with Image.open(writer.directory / item["path"]) as saved:
            self.assertEqual(saved.getpixel((0, 0)), (2, 1, 0, 3))
            self.assertEqual(saved.getpixel((0, 1)), (8, 7, 6, 9))
        row, = self.rows("camera/rgb/images_index.csv")
        self.assertEqual(row["file_path"], item["path"])
        self.assertEqual([row["frame_id"], row["ts"], row["ros_frame_id"]], ["123", "1.000000003", "sensor"])
        msg.step = 1
        with self.assertRaisesRegex(ValueError, "stride"):
            validate_sample(PREFIX + "camera/rgb", msg)
        with self.assertRaises(ValueError):
            writer.write_sample(msg, 124, 2_000_000_003)

    def test_video_preserves_receive_intervals_and_padded_bgra_rows(self):
        writer = self.writer("camera/rgb")
        offsets = [0, 20_123_456, 20_123_999, 82_000_000]
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (12, 34, 56)]
        for i, (color, offset) in enumerate(zip(colors, offsets)):
            line = bytes((*color, 255)) * 32 + b"padding!"
            msg = Msg(header=self.header, width=32, height=16, encoding="bgra8",
                      step=len(line), data=line * 16, is_bigendian=False)
            result = writer.write_sample(msg, 20 + i, 999, steady_ns=5_000_000_000 + offset)
            self.assertEqual(result["video_frame"], i)
        writer.finish_part()
        self.assertFalse((writer.directory / "images").exists())
        with av.open(str(writer.directory / "video.mp4")) as video:
            self.assertEqual(video.streams.video[0].codec_context.name, "h264")
            frames = list(video.decode(video=0))
        pts = [f.pts * f.time_base * 1_000_000 for f in frames]
        self.assertEqual(pts, [0, 20_123, 20_124, 82_000])
        for frame, color in zip(frames, colors):
            np.testing.assert_allclose(frame.to_ndarray(format="bgr24").mean(axis=(0, 1)), color, atol=5)
        rows = self.rows("camera/rgb/images_index.csv")
        self.assertEqual([int(r["video_pts_us"]) for r in rows], pts)
        self.assertEqual([int(r["timestamp_ns"]) for r in rows], [999] * 4)

    def test_video_rejects_resolution_change_instead_of_rescaling(self):
        writer = self.writer("camera/rgb")
        msg = Msg(header=self.header, width=16, height=16, encoding="mono8",
                  step=16, data=bytes(256), is_bigendian=False)
        writer.write_sample(msg, 1, 0)
        msg.height, msg.data = 32, bytes(512)
        with self.assertRaisesRegex(ValueError, "resolution"):
            writer.write_sample(msg, 2, 10)
        self.assertEqual(len(self.rows("camera/rgb/images_index.csv")), 1)

    def test_big_endian_integer_and_float_depth(self):
        writer = self.writer("camera/depth")
        msg = Msg(width=2, height=1, encoding="16UC1", data=struct.pack(">HH", 1250, 65535),
                  step=4, is_bigendian=1, header=self.header)
        first = writer.write_sample(msg, 1, 1)
        with Image.open(writer.directory / first["path"]) as saved:
            np.testing.assert_array_equal(saved, [[1250, 65535]])
        msg.encoding, msg.step, msg.data = "32FC1", 8, struct.pack(">ff", 1.25, float("nan"))
        second = writer.write_sample(msg, 2, 2)
        with Image.open(writer.directory / second["path"]) as saved:
            np.testing.assert_array_equal(saved, [[1250, 0]])
        rows = self.rows("camera/depth/depth_index.csv")
        self.assertEqual([r["source_encoding"] for r in rows], ["16UC1", "32FC1"])
        self.assertEqual([(r["encoding"], r["step"], r["unit"]) for r in rows], [("16UC1", "4", "mm")] * 2)
        self.assertEqual(rows[1]["source_step"], "8")
        self.assertEqual(rows[1]["source_is_bigendian"], "1")

    def test_depth_rounds_millimetres_and_masks_invalid_values(self):
        writer = self.writer("camera/depth", depth_unit="mm")
        data = struct.pack("<5f4x5f4x", 1.2344, 1.2346, 65.535, 65.536, 0.0001,
                           0, -1, np.inf, -np.inf, np.nan)
        msg = Msg(width=5, height=2, encoding="32FC1", data=data, step=24, is_bigendian=0, header=self.header)
        item = writer.write_sample(msg, 1, 7)
        path = writer.directory / item["path"]
        # Check the PNG bit depth and colour type independently of Pillow's decoded mode.
        self.assertEqual(path.read_bytes()[24:26], bytes([16, 0]))
        with Image.open(path) as saved:
            self.assertEqual(saved.format, "PNG")
            np.testing.assert_array_equal(saved, [[1234, 1235, 65535, 0, 0], [0] * 5])

    def test_raw_depth_preserves_original_values_and_units(self):
        writer = self.writer("camera/depth", depth_unit="raw")
        for i, (encoding, pixels) in enumerate([
            ("32FC1", np.array([[1.23456, np.nan, np.inf]], dtype=">f4")),
            ("16UC1", np.array([[0, 1250, 65535]], dtype=">u2")),
        ], 1):
            msg = Msg(width=3, height=1, encoding=encoding, data=pixels.tobytes(), step=pixels.nbytes,
                      is_bigendian=1, header=self.header)
            item = writer.write_sample(msg, i, i)
            saved = np.load(writer.directory / item["path"], allow_pickle=False)
            self.assertEqual(saved.dtype, pixels.dtype)
            np.testing.assert_array_equal(saved, pixels)
        self.assertEqual([r["unit"] for r in self.rows("camera/depth/depth_index.csv")], ["m", "raw"])

    def test_scan_retains_invalid_beams_and_seconds(self):
        writer = self.writer("lidar/lidar")
        msg = Msg(header=self.header, ranges=[np.nan, np.inf, 2.5], intensities=[],
                  angle_min=-1, angle_max=1, angle_increment=1, time_increment=0.01, scan_time=0.03,
                  range_min=0.3, range_max=10)
        image = writer.write_sample(msg, 1, 7)
        with np.load(writer.directory / image["path"], allow_pickle=False) as scan:
            np.testing.assert_array_equal(scan["ranges"], msg.ranges)
            self.assertEqual(scan["time_increment"], 0.01)
            self.assertEqual(scan["intensities"].size, 0)

    def test_packed_cloud_endian_multi_component_and_padding(self):
        writer = self.writer("lidar/lidar3d")
        msg = Msg(header=self.header, width=1, height=2, is_bigendian=True, is_dense=False,
                  fields=[Msg(name="x", offset=0, count=1, datatype=7),
                          Msg(name="bins", offset=6, count=2, datatype=4)],
                  data=struct.pack(">f2xHH6xf2xHH6x", 1.5, 10, 20, -1.25, 30, 40), point_step=12, row_step=16)
        item = writer.write_sample(msg, 1, 0)
        header, packed = (writer.directory / item["path"]).read_bytes().split(b"DATA binary\n")
        self.assertIn(b"COUNT 1 2\n", header)
        self.assertEqual(struct.unpack("<fHHfHH", packed), (1.5, 10, 20, -1.25, 30, 40))
        msg.fields[1].offset = 10
        with self.assertRaisesRegex(ValueError, "layout"):
            validate_sample(PREFIX + "lidar/lidar3d", msg)

    def test_odom_trajectory_requires_base_link(self):
        writer = self.writer("chassis/odom")
        xyz = Msg(x=1.0, y=2.0, z=3.0)
        pose = Msg(position=xyz, orientation=Msg(x=0.0, y=0.0, z=0.0, w=1.0))
        msg = Msg(header=self.header, child_frame_id="sensor", pose=Msg(pose=pose, covariance=[2] * 36),
                  twist=Msg(twist=Msg(linear=xyz, angular=xyz), covariance=[3] * 36))
        writer.write_sample(msg, 1, 0)
        self.assertFalse((writer.directory / "base_link_pose.csv").exists())
        msg.child_frame_id = "base_link"
        result = writer.write_sample(msg, 3, 5)
        self.assertEqual(result, {"row": 2, "path": "odometry.csv"})
        row = self.rows("chassis/odom/odometry.csv")[1]
        self.assertEqual(json.loads(row["pose_covariance"]), [2] * 36)
        self.assertEqual(row["v_linear_z"], "3.0")
        pose_row, = self.rows("chassis/odom/base_link_pose.csv")
        self.assertEqual(pose_row["yaw"], "0.0")

    def test_calibration_is_versioned_only_when_parameters_change(self):
        writer = self.writer("camera/intrinsics")
        msg = Msg(header=self.header, width=640, height=480, k=np.eye(3).flatten())
        first = writer.write_sample(msg, 1, 100)
        self.header.stamp.nanosec = 100
        self.assertEqual(writer.write_sample(msg, 2, 200), first)
        msg.k[0] = 20
        updated = writer.write_sample(msg, 3, 300)
        self.assertNotEqual(first, updated)
        for item, start, focal in [(first, 100, 1.0), (updated, 300, 20.0)]:
            calibration = yaml.safe_load((writer.directory / item["path"]).read_text())
            self.assertEqual(calibration["valid_from_ns"], start)
            self.assertEqual(calibration["data"]["k"][0], focal)

    def test_pcm_payload_offsets_and_header(self):
        writer = self.writer("audio/mic", audio_encoding="pcm_s16le", channels=2, sample_rate=8000)
        msg = Msg(timestamp_ns=0, sequence=42, data=bytes(range(32)), duration_s=0.0)
        writer.write_sample(msg, 1, 7)
        msg.sequence += 1
        item = writer.write_sample(msg, 2, 1_000_007)
        writer.finish_part()
        self.assertEqual(item, {"path": "audio.wav", "offset": 32, "length": 32, "duration_ns": 1_000_000})
        with wave.open(str(writer.directory / item["path"]), "rb") as audio:
            self.assertEqual(audio.getnframes(), 16)
            self.assertEqual(audio.readframes(16), msg.data * 2)

    def test_unconfirmed_audio_metadata_keeps_original_bytes(self):
        writer = self.writer("audio/mic")
        msg = Msg(timestamp_ns=0, sequence=0, data=b"encoded", duration_s=0.0)
        item = writer.write_sample(msg, 1, 0)
        writer.finish_part()
        self.assertEqual((writer.directory / item["path"]).read_bytes(), b"encoded")
        self.assertIsNone(item["duration_ns"])

    def test_pcm_rolls_over_before_riff_length_overflows(self):
        writer = self.writer("audio/mic", audio_encoding="pcm_s16le", channels=1, sample_rate=8000)
        msg = Msg(timestamp_ns=0, sequence=1, data=b"abcdef", duration_s=0.0)
        with patch("robonix_record.writers._MAX_WAV_PAYLOAD", 10):
            first = writer.write_sample(msg, 1, 10)
            second = writer.write_sample(msg, 2, 20)
        writer.finish_part()
        self.assertNotEqual(first["path"], second["path"])
        for item in (first, second):
            self.assertEqual(item["offset"], 0)
            with wave.open(str(writer.directory / item["path"]), "rb") as audio:
                self.assertEqual(audio.readframes(3), msg.data)

    def test_feedback_sentinels_and_unknown_fields(self):
        writer = self.writer("gnss/rtk_status")
        msg = Msg(header=self.header, solution_epoch_ms=2**60, solution_epoch_valid=False, hdop=np.nan)
        item = writer.write_sample(msg, 1, 0)
        row = json.loads((writer.directory / item["path"]).read_text())
        self.assertEqual(row["data"]["solution_epoch_ms"], 2**60)
        self.assertIs(row["data"]["solution_epoch_valid"], False)
        self.assertEqual(row["data"]["hdop"], "nan")
        joints = self.writer("arm/joint_states")
        item = joints.write_sample(Msg(name=["wrist"], position=[1.2], velocity=[], effort=[]), 1, 0)
        self.assertEqual(json.loads((joints.directory / item["path"]).read_text())["data"]["velocity"], [])
        health = self.writer("health/stream")
        item = health.write_sample(Msg(state=FieldMask(paths=["motor", "temperature"])), 1, 0)
        raw = json.loads((health.directory / item["path"]).read_text())
        self.assertEqual(raw["data"]["state"]["paths"], ["motor", "temperature"])

    def test_invalid_chassis_json_is_not_a_successful_diagnosis(self):
        writer = self.writer("chassis/diagnostics")
        payloads = ["truncated {", '{"stamp_s":NaN}']
        for n, text in enumerate(payloads, 1):
            item = writer.write_sample(Msg(data=text), n, n)
        lines = (writer.directory / item["path"]).read_text().splitlines()
        self.assertEqual(len(lines), len(payloads))
        for line, original in zip(lines, payloads):
            row = json.loads(line)
            self.assertIn("parse_error", row)
            self.assertEqual(row["data"]["data"], original)
