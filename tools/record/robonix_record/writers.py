# SPDX-License-Identifier: MulanPSL-2.0
"""Write one sensor stream in receive order, within a single recording segment."""

from __future__ import annotations

import csv
import json
import math
import re
import wave
import zlib
from collections.abc import Sequence
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import yaml
from PIL import Image

_PREFIX = "robonix/primitive/"
_MAX_WAV_PAYLOAD = (1 << 32) - 37  # RIFF length includes 36 bytes of headers.
CALIBRATION = {_PREFIX + "camera/intrinsics", _PREFIX + "camera/extrinsics"}
# The deployment can override an IDL. Match both the v1 type and the contract ID.
SUPPORTED = {
    _PREFIX + "camera/rgb": ("sensor_msgs/msg/Image", "images_index.csv"),
    _PREFIX + "camera/depth": ("sensor_msgs/msg/Image", "depth_index.csv"),
    _PREFIX + "camera/intrinsics": ("sensor_msgs/msg/CameraInfo", "camera_calib.yaml"),
    _PREFIX + "camera/extrinsics": ("geometry_msgs/msg/TransformStamped", "camera_calib.yaml"),
    _PREFIX + "lidar/lidar": ("sensor_msgs/msg/LaserScan", "scan_index.csv"),
    _PREFIX + "lidar/lidar3d": ("sensor_msgs/msg/PointCloud2", "lidar_index.csv"),
    _PREFIX + "imu/imu": ("sensor_msgs/msg/Imu", "imu.csv"),
    _PREFIX + "imu/compass": ("imu/msg/CompassHeading", "compass.csv"),
    _PREFIX + "chassis/odom": ("nav_msgs/msg/Odometry", "odometry.csv"),
    _PREFIX + "quadruped/odom": ("nav_msgs/msg/Odometry", "odometry.csv"),
    _PREFIX + "chassis/status": ("std_msgs/msg/String", "status.jsonl"),
    _PREFIX + "chassis/diagnostics": ("std_msgs/msg/String", "diagnostics.jsonl"),
    _PREFIX + "gnss/fix": ("sensor_msgs/msg/NavSatFix", "fix.csv"),
    _PREFIX + "gnss/velocity": ("geometry_msgs/msg/TwistStamped", "velocity.csv"),
    _PREFIX + "gnss/rtk_status": ("gnss/msg/GnssStatus", "rtk_status.jsonl"),
    _PREFIX + "audio/mic": ("audio/msg/AudioChunk", "audio_index.csv"),
    _PREFIX + "arm/joint_states": ("sensor_msgs/msg/JointState", "joint_states.jsonl"),
    _PREFIX + "arm/end_pose": ("geometry_msgs/msg/Pose", "end_pose.csv"),
    _PREFIX + "arm/end_pose_stamped": ("geometry_msgs/msg/PoseStamped", "end_pose_stamped.csv"),
    _PREFIX + "arm/state": ("arm/msg/ArmState", "arm_state.jsonl"),
    _PREFIX + "gripper/state": ("gripper/msg/GripperState", "gripper.csv"),
    _PREFIX + "hand/state_joint": ("hand/msg/JointState", "hand_joints.jsonl"),
    _PREFIX + "hand/state_finger": ("hand/msg/FingerState", "hand_fingers.jsonl"),
    _PREFIX + "health/stream": ("health/srv/StreamHealthState", "health.jsonl"),
    _PREFIX + "clock/watch_status": ("clock_msgs/srv/WatchClockStatus", "clock_status.jsonl"),
}
_COLORS = {"rgb8": "RGB", "bgr8": "BGR", "rgba8": "RGBA", "bgra8": "BGRA", "mono8": "L"}
_VIDEO_FORMATS = {"rgb8": "rgb24", "bgr8": "bgr24", "rgba8": "rgba", "bgra8": "bgra", "mono8": "gray"}
_VIDEO_TIME_BASE = Fraction(1, 1_000_000)
_DEPTH = {"16uc1": "u2", "mono16": "u2", "32fc1": "f4"}
DEPTH_PNG_LEVEL = 3
_POINT_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def _plain(value):
    """Preserve defaults and integer widths across ROS messages and protobufs."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "get_fields_and_field_types"):
        keys = value.get_fields_and_field_types()
    elif hasattr(value, "DESCRIPTOR"):
        keys = value.DESCRIPTOR.fields_by_name
    elif isinstance(value, (Sequence, np.ndarray)):
        return [_plain(item) for item in value]
    else:
        keys = vars(value)
    return {k: _plain(getattr(value, k)) for k in keys}


def _columns(data, prefix=""):
    for key, value in data.items():
        if isinstance(value, dict):
            yield from _columns(value, prefix + key + "_")
        else:
            yield prefix + key, json.dumps(value, separators=(",", ":")) if isinstance(value, list) else value


def _image_layout(msg, depth):
    encoding = msg.encoding.lower()
    if encoding not in (_DEPTH if depth else _COLORS):
        raise ValueError(f"Unsupported image encoding {msg.encoding!r}")
    channels = len(_COLORS.get(encoding, "L"))
    dtype = np.dtype((">" if msg.is_bigendian else "<") + _DEPTH.get(encoding, "u1"))
    h, w, step = msg.height, msg.width, msg.step
    if h < 1 or w < 1 or step < w * channels * dtype.itemsize or len(msg.data) != h * step:
        raise ValueError("Image dimensions or row stride do not match its payload")
    return dtype


def _millimetres(pixels):
    if pixels.dtype.kind != "f":
        return pixels.astype(np.uint16, copy=False)
    # Round the received float32 value before narrowing. Zero marks invalid depth.
    mm = np.multiply(pixels, 1000, dtype=np.float64)
    np.rint(mm, out=mm)
    mm[~((mm >= 1) & (mm <= 65535))] = 0
    return mm.astype(np.uint16)


def _cloud_layout(msg):
    if (not 0 < len(msg.fields) <= 64 or msg.width < 0 or msg.height < 1 or msg.point_step < 1
            or msg.row_step < msg.width * msg.point_step or len(msg.data) != msg.row_step * msg.height):
        raise ValueError("Invalid PointCloud2 dimensions or row stride")
    names, formats, offsets = [], [], []
    for field in msg.fields:
        code = _POINT_TYPES.get(field.datatype)
        if not code or field.count < 1 or field.offset < 0 or field.offset + field.count * int(code[1]) > msg.point_step:
            raise ValueError("Invalid PointCloud2 field layout")
        name = field.name
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name) or name in names:
            name = f"field_{len(names)}"
            while name in names:
                name += "_"
        names.append(name)
        formats.append((np.dtype((">" if msg.is_bigendian else "<") + code), (field.count,)))
        offsets.append(field.offset)
    if sum(t.itemsize * count for t, (count,) in formats) > msg.point_step:
        raise ValueError("Overlapping PointCloud2 fields exceed the point stride")
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})


def _write_cloud(path, msg):
    dtype = _cloud_layout(msg)
    raw = np.ndarray((msg.height, msg.width), dtype, buffer=bytes(msg.data),
                     strides=(msg.row_step, msg.point_step))
    # PCD binary uses packed little-endian fields, with no per-row padding.
    packed = np.empty(raw.shape, [(name, dtype[name].newbyteorder("<")) for name in dtype.names])
    for name in dtype.names:
        packed[name] = raw[name]
    types = [dtype[name].base for name in dtype.names]
    header = [
        "VERSION .7",
        "FIELDS " + " ".join(dtype.names),
        "SIZE " + " ".join(str(t.itemsize) for t in types),
        "TYPE " + " ".join(t.kind.upper() for t in types),
        "COUNT " + " ".join(str(f.count) for f in msg.fields),
        f"WIDTH {msg.width}", f"HEIGHT {msg.height}", "VIEWPOINT 0 0 0 1 0 0 0",
        f"POINTS {packed.size}", "DATA binary",
    ]
    with path.open("xb") as out:
        out.write(("\n".join(header) + "\n").encode("ascii"))
        packed.tofile(out)
    return {"point_count": packed.size, "width": msg.width, "height": msg.height, "is_dense": msg.is_dense,
            "source_fields": json.dumps(_plain(msg.fields)), "point_step": msg.point_step,
            "row_step": msg.row_step, "is_bigendian": msg.is_bigendian}


def validate_sample(contract_id: str, message) -> None:
    """Reject unusable payloads before a required stream starts the session."""
    if contract_id not in SUPPORTED:
        raise ValueError(f"Unsupported recording contract {contract_id}")
    name = contract_id.removeprefix(_PREFIX)
    if name in ("camera/depth", "camera/rgb"):
        _image_layout(message, name == "camera/depth")
    elif name == "lidar/lidar3d":
        _cloud_layout(message)
    elif name == "lidar/lidar":
        if not len(message.ranges) or len(message.intensities) not in (0, len(message.ranges)):
            raise ValueError("LaserScan must include ranges and matching or empty intensities")
    elif name == "audio/mic":
        if not len(message.data):
            raise ValueError("Empty audio chunk")
    elif name.endswith("/odom"):
        _odometry(message)
    elif name == "camera/intrinsics":
        if len(message.k) != 9 or message.width <= 0 or message.height <= 0:
            raise ValueError("Invalid camera intrinsics")
    elif name == "camera/extrinsics" and (not message.header.frame_id or not message.child_frame_id):
        raise ValueError("Camera extrinsics need a parent frame and a child frame")


def _odometry(msg):
    pose, twist = msg.pose.pose, msg.twist.twist
    p, q = pose.position, pose.orientation
    return {"v_linear_x": twist.linear.x, "v_linear_y": twist.linear.y, "v_angular_z": twist.angular.z,
                "frame_id": msg.header.frame_id, "child_frame_id": msg.child_frame_id,
                "x": p.x, "y": p.y, "z": p.z, "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w,
                "v_linear_z": twist.linear.z, "v_angular_x": twist.angular.x, "v_angular_y": twist.angular.y,
                "pose_covariance": json.dumps(_plain(msg.pose.covariance)),
                "twist_covariance": json.dumps(_plain(msg.twist.covariance))}


def _base_pose(row):
    x, y, z, w = (row[k] for k in ("qx", "qy", "qz", "qw"))
    if not row["frame_id"] or row["child_frame_id"] != "base_link":
        return None
    if not math.isclose(math.hypot(x, y, z, w), 1, abs_tol=1e-4):
        return None
    return {"t": row["t"], "x": row["x"], "y": row["y"], "z": row["z"],
                "roll": math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
                "pitch": math.asin(max(-1, min(1, 2 * (w*y - z*x)))),
                "yaw": math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))}


class _Writer:
    """Keep tables and media handles open for one part of a stream."""

    def __init__(self, contract_id, directory, options):
        self.name = contract_id.removeprefix(_PREFIX)
        self.filename = SUPPORTED[contract_id][1]
        self.directory = directory
        self.options = options
        self.files = ExitStack()
        self.tables = {}
        self.row = 0
        self.calibration = None
        self.audio = None
        self.audio_path = "audio.wav"
        self.offset = 0
        self.video = None

    def _open(self, filename):
        path = self.directory / filename
        return self.files.enter_context(path.open("x", encoding="utf-8", newline="", buffering=1))

    def _append(self, filename, row):
        if filename not in self.tables:
            table = csv.DictWriter(self._open(filename), fieldnames=list(row))
            table.writeheader()
            self.tables[filename] = table
        self.tables[filename].writerow(row)

    def _write_video(self, msg, steady_ns):
        _image_layout(msg, False)
        if self.video is None:
            self.video = self.files.enter_context(av.open(str(self.directory / "video.mp4"), "w",
                                                          options={"movflags": "+faststart"}))
            stream = self.video.add_stream("libx264")
            stream.width, stream.height = msg.width, msg.height
            stream.pix_fmt = "yuv444p" if msg.width % 2 or msg.height % 2 else "yuv420p"
            stream.time_base = stream.codec_context.time_base = _VIDEO_TIME_BASE
            stream.options = {"preset": "veryfast", "crf": "18", "tune": "zerolatency"}
            stream.thread_count = 2
            self.video_start = steady_ns
            self.video_pts = -1
        stream = self.video.streams.video[0]
        if (msg.width, msg.height) != (stream.width, stream.height):
            raise ValueError("RGB resolution changed within a video part")
        encoding = msg.encoding.lower()
        channels = len(_COLORS[encoding])
        pixels = np.ndarray((msg.height, msg.width, channels), np.uint8, buffer=bytes(msg.data),
                            strides=(msg.step, channels, 1))
        if channels == 1:
            pixels = pixels[:, :, 0]
        frame = av.VideoFrame.from_ndarray(pixels, format=_VIDEO_FORMATS[encoding])
        # Keep the same clock as the session timeline, even for repeated device stamps.
        self.video_pts = max(self.video_pts + 1, (steady_ns - self.video_start) // 1000)
        frame.pts, frame.time_base = self.video_pts, _VIDEO_TIME_BASE
        self.video.mux(stream.encode(frame))
        self.row += 1
        return {"file_path": "video.mp4", "video_frame": self.row - 1, "video_pts_us": self.video_pts,
                "width": msg.width, "height": msg.height, "encoding": msg.encoding,
                "step": msg.step, "is_bigendian": msg.is_bigendian, "unit": ""}

    def _write_image(self, msg, sample_id):
        depth = self.name == "camera/depth"
        dtype = _image_layout(msg, depth)
        folder = "depth" if depth else "images"
        layout = dict(encoding=msg.encoding, step=msg.step, is_bigendian=msg.is_bigendian, unit="")
        suffix = "png"
        if depth:
            pixels = np.ndarray((msg.height, msg.width), dtype, buffer=bytes(msg.data),
                                strides=(msg.step, dtype.itemsize))
            layout.update(source_encoding=msg.encoding, source_step=msg.step, source_is_bigendian=msg.is_bigendian)
            if self.options.get("depth_unit", "mm") == "raw":
                suffix = "npy"
                layout.update(unit="m" if dtype.kind == "f" else "raw", step=msg.width * dtype.itemsize)
            else:
                pixels = _millimetres(pixels)
                layout.update(encoding="16UC1", step=msg.width * 2, is_bigendian=0, unit="mm")
        relative = f"{folder}/{sample_id:06d}.{suffix}"
        (self.directory / folder).mkdir(exist_ok=True)
        with (self.directory / relative).open("xb") as out:
            if suffix == "npy":
                np.save(out, pixels, allow_pickle=False)
            elif depth:
                Image.fromarray(pixels).save(out, format="PNG", compress_type=zlib.Z_DEFAULT_STRATEGY,
                                             compress_level=self.options.get("png_compress_level", DEPTH_PNG_LEVEL))
            else:
                raw = _COLORS[msg.encoding.lower()]
                mode = raw.replace("BGR", "RGB")
                image = Image.frombytes(mode, (msg.width, msg.height), bytes(msg.data), "raw", raw, msg.step)
                # Skip the match search to keep up with high-rate uncompressed camera output.
                level = self.options.get("png_compress_level", 1)
                image.save(out, format="PNG", compress_level=level, compress_type=zlib.Z_HUFFMAN_ONLY)
        return {"file_path": relative, "width": msg.width, "height": msg.height, **layout}

    def _write_lidar(self, msg, sample_id):
        cloud = self.name == "lidar/lidar3d"
        folder, suffix = ("lidar", "pcd") if cloud else ("scan", "npz")
        relative = f"{folder}/{sample_id:06d}.{suffix}"
        (self.directory / folder).mkdir(exist_ok=True)
        if cloud:
            return dict(file_path=relative, **_write_cloud(self.directory / relative, msg))
        validate_sample(_PREFIX + self.name, msg)
        with (self.directory / relative).open("xb") as out:
            np.savez(out, ranges=np.asarray(msg.ranges, dtype=np.float32),
                     intensities=np.asarray(msg.intensities, dtype=np.float32),
                     angle_min=msg.angle_min, angle_max=msg.angle_max, angle_increment=msg.angle_increment,
                     time_increment=msg.time_increment, scan_time=msg.scan_time,
                     range_min=msg.range_min, range_max=msg.range_max)
        return {"file_path": relative, "beam_count": len(msg.ranges)}

    def _write_calibration(self, msg, sample_id, timestamp_ns):
        validate_sample(_PREFIX + self.name, msg)
        data = _plain(msg)
        # Repeated CameraInfo publications can change the stamp without recalibrating.
        data["header"].pop("stamp", None)
        if data != self.calibration:
            if self.calibration is not None:
                self.filename = f"camera_calib_{sample_id:06d}.yaml"
            with (self.directory / self.filename).open("x", encoding="utf-8") as out:
                yaml.safe_dump({"valid_from_ns": timestamp_ns, "data": data}, out, sort_keys=False)
            self.calibration = data
        return {"path": self.filename}

    def _write_audio(self, msg, sample_id, timestamp_ns):
        validate_sample(_PREFIX + self.name, msg)
        encoding = self.options.get("audio_encoding", "unknown")
        rate = self.options.get("sample_rate")
        channels = self.options.get("channels")
        width = {"pcm_u8": 1, "pcm_s16le": 2, "pcm_s24le": 3, "pcm_s32le": 4}.get(encoding)
        pcm = bool(width and channels and rate)
        data = bytes(msg.data)
        if pcm and len(data) % (width * channels):
            raise ValueError("Incomplete PCM frame")
        if pcm and len(data) > _MAX_WAV_PAYLOAD:
            raise ValueError("Audio chunk exceeds the WAV size limit")
        if pcm and self.offset + len(data) > _MAX_WAV_PAYLOAD:
            self.audio.close()
            self.audio = None
            self.offset = 0
            self.audio_path = f"audio_{sample_id:06d}.wav"
        path = self.audio_path if pcm else "audio.bin"
        if self.audio is None:
            if pcm:
                self.audio = wave.open(str(self.directory / path), "wb")  # noqa: SIM115 - closed on roll or finish
                self.audio.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            else:
                self.audio = self.files.enter_context((self.directory / path).open("xb"))
        duration = round(msg.duration_s * 1e9) if msg.duration_s > 0 else None
        if pcm:
            self.audio.writeframesraw(data)
            duration = round(len(data) * 1e9 / (width * channels * rate))
        else:
            self.audio.write(data)
        location = {"offset": self.offset, "length": len(data), "duration_ns": duration}
        self._append(self.filename, dict(sample_id=sample_id, timestamp_ns=timestamp_ns, file_path=path,
                                         source_timestamp_ns=msg.timestamp_ns, sequence=msg.sequence, **location,
                                         source_duration_s=msg.duration_s, encoding=encoding,
                                         sample_rate=rate, channels=channels))
        self.offset += len(data)
        return dict(path=path, **location)

    def write_sample(self, message, sample_id: int, timestamp_ns: int, *, steady_ns=None) -> dict:
        if _PREFIX + self.name in CALIBRATION:
            return self._write_calibration(message, sample_id, timestamp_ns)
        if self.name == "audio/mic":
            return self._write_audio(message, sample_id, timestamp_ns)
        t = f"{timestamp_ns // 1_000_000_000}.{timestamp_ns % 1_000_000_000:09d}"
        if self.name.startswith(("camera/", "lidar/")):
            if self.name == "camera/rgb" and self.options.get("rgb_format", "mp4") == "mp4":
                media = self._write_video(message, timestamp_ns if steady_ns is None else steady_ns)
            elif self.name.startswith("camera/"):
                media = self._write_image(message, sample_id)
            else:
                media = self._write_lidar(message, sample_id)
            self._append(self.filename, dict(frame_id=sample_id, ts=t, timestamp_ns=timestamp_ns,
                                             ros_frame_id=message.header.frame_id, **media))
            location = {"path": media["file_path"]}
            if "video_frame" in media:
                location.update(video_frame=media["video_frame"], video_pts_us=media["video_pts_us"])
            return location

        row = {"sample_id": sample_id, "timestamp_ns": timestamp_ns}
        if self.name.endswith("/odom"):
            row.update(t=t, **_odometry(message))
            pose = _base_pose(row)
            if pose:
                self._append("base_link_pose.csv", pose)
            self._append(self.filename, row)
        elif self.filename.endswith(".jsonl"):
            row["data"] = _plain(message)
            if self.name in ("chassis/status", "chassis/diagnostics"):
                try:
                    parsed = json.loads(message.data)
                    # Python's decoder accepts NaN and Infinity, which JSONL cannot encode.
                    json.dumps(parsed, allow_nan=False)
                    row["parsed"] = parsed
                except (ValueError, RecursionError) as error:
                    row["parse_error"] = str(error)
            if self.filename not in self.tables:
                self.tables[self.filename] = self._open(self.filename)
            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
            self.tables[self.filename].write(line + "\n")
        else:
            row.update(_columns(_plain(message)))
            self._append(self.filename, row)
        self.row += 1
        return {"path": self.filename, "row": self.row}

    def finish_part(self):
        video, self.video = self.video, None
        try:
            if video is not None:
                video.mux(video.streams.video[0].encode(None))
            if isinstance(self.audio, wave.Wave_write):
                self.audio.close()
        finally:
            self.files.close()
        if video is not None:
            # A successful enqueue does not guarantee an MP4 sample made it to the final index.
            with av.open(str(self.directory / "video.mp4")) as saved:
                if saved.streams.video[0].frames != self.row:
                    raise ValueError("Video frame count does not match the recorded index")


def select_writer(contract_id: str, directory: Path, options: dict) -> _Writer:
    if contract_id not in SUPPORTED:
        raise ValueError(f"Unsupported recording contract {contract_id}")
    return _Writer(contract_id, directory, options)
