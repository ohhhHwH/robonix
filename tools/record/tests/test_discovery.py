# SPDX-License-Identifier: MulanPSL-2.0
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock

import yaml
from robonix_api import (
    Capability,
    CapabilityProvider,
    CapabilityTimeDescriptor,
    ContractDescriptor,
    Kind,
    LifecycleState,
    Ros2Params,
    Transport,
)
from robonix_record.discovery import discover_streams, resolve_body

PREFIX = "robonix/primitive/"
WEBOTS = Path(__file__).resolve().parents[3] / "robots/pal-tiago/deploy/webots"
CONFIG = Path(__file__).resolve().parents[1] / "examples/webots.yaml"
MANIFEST = WEBOTS / "robonix_manifest.yaml"


def topic(suffix, message="sensor_msgs/msg/Image"):
    return ContractDescriptor(PREFIX + suffix, "1", Kind.PRIMITIVE, "topic_out", message)


def device(name, *suffixes):
    caps = tuple(
        Capability(name, Kind.PRIMITIVE, PREFIX + suffix, Transport.ROS2, params=Ros2Params("best_effort"))
        for suffix in suffixes
    )
    return CapabilityProvider(name, Kind.PRIMITIVE, PREFIX, state=LifecycleState.ACTIVE,
                              registration_id="first", capabilities=caps)


class DiscoveryTest(TestCase):
    def setUp(self):
        self.atlas = MagicMock()
        self.atlas.query.return_value = [device("soma")]
        self.channel = self.atlas.connect_channel.return_value.__enter__.return_value
        self.channel.call.return_value = SimpleNamespace(
            robot_id="tiago_webots", yaml_text=(WEBOTS / "soma.yaml").read_text()
        )
        self.atlas.list_contracts.return_value = [
            topic("camera/rgb"), topic("camera/depth"),
            topic("camera/intrinsics", "sensor_msgs/msg/CameraInfo"),
            topic("lidar/lidar", "sensor_msgs/msg/LaserScan"),
            topic("chassis/odom", "nav_msgs/msg/Odometry"),
            topic("audio/mic", "audio/msg/AudioChunk"),
            ContractDescriptor(PREFIX + "health/stream", "1", mode="rpc_server_stream",
                               io_srv_type="health/srv/StreamHealthState"),
        ]

    def test_webots_resolves_deployment_names_and_required_streams(self):
        config = yaml.safe_load(CONFIG.read_text())
        body = resolve_body(self.atlas, MANIFEST, config)
        self.channel.call.assert_called_once_with({"robot_id": "tiago_webots"}, timeout=5)
        self.atlas.connect_channel.return_value.__exit__.assert_called_once()
        self.assertNotIn("VLM_API_KEY", str(body))
        self.atlas.query.return_value = [
            device("tiago_camera", "camera/rgb", "camera/depth", "camera/intrinsics"),
            device("tiago_lidar", "lidar/lidar"), device("tiago_chassis", "chassis/odom"),
            device("tiago_webots_camera", "camera/rgb"), device("other", "camera/rgb"),
        ]
        streams, skipped = discover_streams(self.atlas, body, config)
        self.assertFalse(skipped)
        self.assertEqual(len(streams), 5)
        self.assertEqual(sum(s.required for s in streams), 4)
        self.assertEqual({s.provider_id for s in streams}, set(config["providers"]))
        depth = next(s for s in streams if s.contract_id.endswith("/camera/depth"))
        self.assertEqual(depth.options, {"depth_unit": "mm", "png_compress_level": 3})

    def test_explicit_ownership_is_required_without_soma(self):
        config = {"soma": False, "robot_id": "tiago_webots"}
        for providers in ([], ["other"]):
            with self.assertRaises(ValueError):
                resolve_body(self.atlas, MANIFEST, dict(config, providers=providers))
        body = resolve_body(self.atlas, MANIFEST, dict(config, providers=["tiago_camera"]))
        self.assertEqual(body["providers"], ["tiago_camera"])
        self.atlas.query.assert_not_called()

    def test_rate_limits_override_by_instance(self):
        body = {"providers": ["front", "rear"]}
        self.atlas.query.return_value = [device(pid, "camera/rgb") for pid in body["providers"]]
        options = {"camera/rgb": {"max_hz": 15}, "rear:camera/rgb": {"max_hz": 0.5}}
        streams, _ = discover_streams(self.atlas, body, {"options": options})
        self.assertEqual([s.options["max_hz"] for s in streams], [15, 0.5])

    def test_reject_invalid_or_unsafe_limits(self):
        body = {"providers": ["device"]}
        self.atlas.query.return_value = [device("device", "camera/rgb", "camera/intrinsics", "audio/mic")]
        for rate in (0, -1, True, None, "5", float("inf"), float("nan")):
            with self.subTest(rate=rate), self.assertRaisesRegex(ValueError, "max_hz"):
                discover_streams(self.atlas, body, {"options": {"camera/rgb": {"max_hz": rate}}})
        for name in ("camera/intrinsics", "audio/mic", "camera/deph", "typo:camera/depth"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "max_hz"):
                discover_streams(self.atlas, body, {"options": {name: {"max_hz": 1}}})

    def test_reject_misspelled_scope_and_unknown_options(self):
        with self.assertRaisesRegex(ValueError, "Unknown recording settings"):
            resolve_body(self.atlas, MANIFEST, {"provdiders": ["tiago_camera"]})
        self.atlas.query.return_value = [device("cam", "camera/rgb")]
        with self.assertRaisesRegex(ValueError, "Unknown options"):
            discover_streams(self.atlas, {"providers": ["cam"]},
                             {"options": {"camera/rgb": {"token": "private"}}})
        with self.assertRaisesRegex(ValueError, "rgb_format"):
            discover_streams(self.atlas, {"providers": ["cam"]},
                             {"options": {"camera/rgb": {"rgb_format": "unknown"}}})

    def test_multi_body_does_not_guess_soma_or_fall_back(self):
        self.atlas.query.return_value.append(device("soma_b"))
        with self.assertRaisesRegex(ValueError, "Multiple Soma"):
            resolve_body(self.atlas, MANIFEST, {})
        config = {"soma_provider": "soma", "robot_id": "another", "providers": ["tiago_camera"]}
        with self.assertRaisesRegex(ValueError, "robot_id"):
            resolve_body(self.atlas, MANIFEST, config)
        self.atlas.query.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            resolve_body(self.atlas, MANIFEST, config)

    def test_two_instances_are_distinct_and_transport_choice_is_stable(self):
        body = {"providers": ["front", "rear"]}
        front = device("front", "camera/rgb")
        ros = replace(front.capabilities[0], time_descriptor=CapabilityTimeDescriptor("sim", "capture"))
        grpc = replace(ros, transport=Transport.GRPC, params=None)
        front = replace(front, capabilities=(grpc, ros))
        self.atlas.query.return_value = [device("rear", "camera/rgb"), front]
        streams, skipped = discover_streams(self.atlas, body, {})
        self.assertFalse(skipped)
        self.assertEqual([s.provider_id for s in streams], ["front", "rear"])
        self.assertEqual([s.options["rgb_format"] for s in streams], ["mp4", "mp4"])
        self.assertEqual(len({s.stream_id for s in streams}), 2)
        self.assertEqual(streams[0].transport, "ros2")
        self.assertEqual(streams[0].qos, "best_effort")
        self.assertEqual(streams[0].time_descriptor["domain_id"], "sim")
        yaml.safe_dump(asdict(streams[0]))
        self.atlas.query.return_value = [replace(front, registration_id="second", capabilities=(ros, grpc))]
        rescanned, skipped = discover_streams(self.atlas, body, {})
        self.assertEqual(rescanned, [replace(streams[0], registration_id="second")])
        self.assertEqual(skipped[0]["provider_id"], "rear")
        self.atlas.query.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            discover_streams(self.atlas, body, {})
        self.assertTrue(self.atlas.query.call_args.kwargs["raise_on_error"])

    def test_selection_attaches_only_matching_camera_calibration(self):
        body = {"providers": ["front", "rear"]}
        self.atlas.query.return_value = [
            device(name, "camera/rgb", "camera/intrinsics") for name in body["providers"]
        ]
        config = {"include": ["front:camera/rgb"], "required": ["rear:camera/depth"]}
        streams, skipped = discover_streams(self.atlas, body, config)
        self.assertEqual([(s.provider_id, s.contract_id) for s in streams], [
            ("front", PREFIX + "camera/intrinsics"), ("front", PREFIX + "camera/rgb")
        ])
        self.assertEqual([e["selector"] for e in skipped if e.get("required")], config["required"])

    def test_required_does_not_narrow_automatic_selection(self):
        body = {"providers": ["front"], "components": {"front": "head"}}
        self.atlas.query.return_value = [device("front", "camera/rgb", "camera/depth", "camera/intrinsics")]
        streams, skipped = discover_streams(self.atlas, body, {"required": ["camera/rgb"]})
        self.assertFalse(skipped)
        self.assertEqual(len(streams), 3)
        self.assertEqual({s.component_id for s in streams}, {"head"})
        self.assertEqual([s.contract_id for s in streams if s.required], [PREFIX + "camera/rgb"])

    def test_no_camera_and_microphone_requires_explicit_permission_and_selection(self):
        body = {"providers": ["drive", "mic"]}
        self.atlas.query.return_value = [device("drive", "chassis/odom"), device("mic", "audio/mic")]
        for config in ({}, {"audio": True}, {"audio": "false", "required": ["audio/mic"]}):
            streams, _ = discover_streams(self.atlas, body, config)
            self.assertEqual([s.provider_id for s in streams], ["drive"])
        config = {"audio": True, "include": [PREFIX + "audio/mic"],
                  "options": {"audio/mic": {"channels": 1}, "mic:audio/mic": {"channels": 2}}}
        streams, _ = discover_streams(self.atlas, body, config)
        self.assertEqual([s.options for s in streams], [{"channels": 2}])

    def test_unknown_types_disabled_inputs_and_auxiliary_streams(self):
        health = device("health", "health/stream")
        self.atlas.query.return_value = [
            replace(health, capabilities=(replace(health.capabilities[0], transport=Transport.GRPC),)),
            device("cam", "camera/rgb", "camera/depth", "demo/stream", "chassis/twist_in"),
            replace(device("rear", "camera/rgb"), state=LifecycleState.INACTIVE),
        ]
        body = {"providers": ["health", "cam", "rear"]}
        self.atlas.list_contracts.return_value.extend([
            topic("camera/depth", "std_msgs/msg/String"), topic("demo/stream"),
            replace(topic("chassis/twist_in"), mode="topic_in"),
        ])
        config = {"exclude": ["camera/rgb"], "required": ["camera/depth"]}
        streams, skipped = discover_streams(self.atlas, body, config)
        self.assertFalse(streams)
        self.assertTrue(any(row.get("required") for row in skipped))
        streams, _ = discover_streams(self.atlas, body, dict(config, auxiliary=True))
        self.assertEqual([(s.provider_id, s.transport) for s in streams], [("health", "grpc")])
        with self.assertRaisesRegex(ValueError, "include cannot be empty"):
            resolve_body(self.atlas, MANIFEST, {"include": []})
