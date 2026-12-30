# SPDX-License-Identifier: MulanPSL-2.0
import json
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest, TestCase
from unittest.mock import patch

import yaml
from robonix_api.codegen import ensure_proto_gen
from robonix_record.cli import _parser, run_session
from robonix_record.discovery import Binding

if not ensure_proto_gen(Path(__file__).resolve().parents[1]):
    raise SkipTest("Run rbnx codegen -p tools/record for the Pilot bindings")
import pilot_pb2 as pb


def frame(kind, **fields):
    data = pb.PilotEvent(event_kind=kind, session_id="s", **fields).SerializeToString()
    return len(data).to_bytes(4, "big") + data


class RtdlTest(TestCase):
    def connect_channel(self, **kwargs):
        return SimpleNamespace(endpoint="/imu", subscribe=self.subscribe, close=lambda: None)

    def subscribe(self, callback):
        self.sample = callback
        callback(SimpleNamespace(sequence=0))

    def record(self, data=b"", *, disconnect=False, ready=bytes(4)):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "session"
        path = str(self.root.parent / "pilot.sock")
        args = _parser().parse_args(["--output", str(self.root), "--rtdl-socket", path,
                                     "--duration", "2", "--startup-timeout", "1"])
        binding = Binding("imu", "sensor", "robonix/primitive/imu/imu", "1", "ros2")
        sent = False

        def stopped():
            nonlocal sent
            if sent or not self.root.exists():
                return False
            sent = True
            self.sample(SimpleNamespace(sequence=1))
            peer.sendall(data)
            if disconnect:
                peer.close()
            return not disconnect

        with (
            socket.socket(socket.AF_UNIX) as listener,
            patch("robonix_record.cli.resolve_body", return_value={"robot_id": "robot"}),
            patch("robonix_record.cli.discover_streams", return_value=([binding], [])),
            patch("robonix_record.cli._prepare_ros"),
            patch("robonix_record.cli.RosBackend"),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            listener.bind(path)
            listener.listen()
            listener.settimeout(3)
            result = pool.submit(run_session, self, args, {}, stopped)
            with listener.accept()[0] as peer:
                peer.sendall(ready)
                return result.result(timeout=4)

    def test_stop_drains_plans_and_execution_without_changing_sensor_counts(self):
        plan = pb.Plan(plan_id="p", session_id="s", auth_session_token="omit-me", nodes=[
            pb.RtdlNode(children=[1], op_id="root"),
            pb.RtdlNode(node_kind=2, op_id="do", description="Move", bind="m", call=pb.CapabilityCall(
                call_id="c", provider_id="arm", contract_id="move",
                args_json='{"distance": 0, "nested": [{"api_key": "omit-me"}]}')),
        ])
        node = pb.RtdlNodeState(plan_id="p", leaf_result=pb.CapabilityCallResult(
            call_id="c", output='{"Authorization": "omit-me", "value": 0}'))
        task = pb.TaskStateEvent(task_id="t", tasks=[pb.TaskSummary(task_id="t", plan_ids=["p"])])
        qc = self.record(b"".join([
            frame(3, status=pb.SessionStatusEvent(message="turn_id=first")),
            frame(0, text_chunk="omit-me"),
            frame(1, plan=plan),
            frame(6, task_state=task),
            frame(4, final_text="Dispatched"),
            frame(3, status=pb.SessionStatusEvent(message="turn_id=next")),
            frame(5, node_state=node),
            frame(2, batch_result=pb.BatchResult(plan_id="p", results=[node])),
            frame(3, status=pb.SessionStatusEvent(state=1)),
        ]))
        self.assertTrue(qc["complete"])
        self.assertEqual(qc["samples"], 1)
        self.assertEqual(qc["rtdl"], {"plans": 1, "events": 7, "unmatched_events": 0, "open_plans": []})
        manifest = yaml.safe_load((self.root / "dataset_manifest.yaml").read_text())
        plans = (self.root / manifest["rtdl_plans"]).read_text()
        events = (self.root / manifest["rtdl_events"]).read_text()
        self.assertNotIn("omit-me", plans + events)
        tree = json.loads(plans)
        self.assertNotIn("auth_session_token", tree)
        self.assertEqual((tree["session_id"], tree["turn_id"], tree["plan_id"]), ("s", "first", "p"))
        self.assertEqual((tree["root_index"], tree["round"], tree["nodes"][0]["node_kind"]), (0, 0, 0))
        self.assertEqual(tree["nodes"][0]["children"], [1])
        self.assertEqual(json.loads(tree["nodes"][1]["call"]["args_json"])["distance"], 0)
        status, task, reply, new, state, batch, done = map(json.loads, events.splitlines())
        self.assertEqual(task["task_state"]["tasks"][0]["plan_ids"], ["p"])
        self.assertEqual((reply["final_text"], new["turn_id"]), ("Dispatched", "next"))
        self.assertEqual(done["turn_id"], "next")
        self.assertEqual((state["turn_id"], batch["turn_id"]), ("first", "first"))
        self.assertEqual(state["node_state"]["node_index"], 0)
        self.assertEqual(batch["batch_result"]["results"], [state["node_state"]])
        times = [row["start_ns"] for row in (status, tree, task, reply, new, state, batch, done)]
        self.assertEqual(times, sorted(times))
        self.assertTrue(0 <= times[0] <= times[-1] <= qc["duration_ns"])

    def test_idle_subscription_is_complete(self):
        qc = self.record()
        self.assertTrue(qc["complete"])
        self.assertEqual(qc["rtdl"]["plans"], 0)

    def test_duplicate_json_fields_cannot_hide_credentials(self):
        self.record(frame(4, final_text='{"nested":{"api_key":"omit-me"},"nested":{}}'))
        event = json.loads((self.root / "task/rtdl_events.jsonl").read_text())
        self.assertEqual(event["final_text"], "[REDACTED]")

    def test_turn_stays_open_before_and_between_plans_until_final_reply(self):
        start = frame(3, status=pb.SessionStatusEvent(message="turn_id=t"))
        planning = frame(3, status=pb.SessionStatusEvent(message="Planning the next step"))
        rounds = [planning + frame(1, plan=pb.Plan(plan_id=pid, round=i, nodes=[pb.RtdlNode()]))
                  + frame(2, batch_result=pb.BatchResult(plan_id=pid, round=i + 1))
                  for i, pid in enumerate(("p1", "p2"))]
        reply = frame(4, final_text="Done")
        other = frame(3, status=pb.SessionStatusEvent(message="turn_id=next"))
        for data in (start, start + rounds[0], start + rounds[0] + reply + planning, start + other + reply):
            qc = self.record(data)
            self.assertFalse(qc["complete"])
            self.assertEqual(qc["rtdl"]["open_turns"], [{"session_id": "s", "turn_id": "t"}])
            self.assertFalse((self.root / "dataset_manifest.yaml").exists())
        qc = self.record(start + b"".join(rounds) + reply)
        self.assertTrue(qc["complete"])
        plans = (self.root / "task/rtdl_plans.jsonl").read_text().splitlines()
        self.assertEqual([(p["turn_id"], p["round"]) for p in map(json.loads, plans)], [("t", 0), ("t", 1)])

    def test_no_open_turn_inferred_without_a_start_or_after_terminal_status(self):
        qc = self.record(frame(3, status=pb.SessionStatusEvent(message="turn_id=t"))
                         + frame(3, status=pb.SessionStatusEvent(state=2))
                         + frame(3, status=pb.SessionStatusEvent(message="Planning the next step")))
        self.assertTrue(qc["complete"])

    def test_events_received_past_duration_are_excluded(self):
        with patch("robonix_record.rtdl.time") as clock:
            clock.monotonic_ns.return_value = 2**63
            qc = self.record(frame(4, final_text="Late"))
        self.assertTrue(qc["complete"])
        self.assertEqual(qc["rtdl"]["events"], 0)

    def test_disconnect_and_open_plan_prevent_publication(self):
        qc = self.record(frame(3, status=pb.SessionStatusEvent(message="turn_id=t"))
                         + frame(1, plan=pb.Plan(plan_id="open")) + frame(4, final_text="Started"),
                         disconnect=True)
        self.assertFalse(qc["complete"])
        self.assertEqual(qc["rtdl"]["open_plans"], [{"session_id": "s", "plan_id": "open"}])
        self.assertEqual({p["event"] for p in qc["problems"]}, {"rtdl_error", "rtdl_incomplete"})
        self.assertFalse((self.root / "dataset_manifest.yaml").exists())

    def test_unmatched_plan_keeps_its_id_without_guessing_a_turn(self):
        qc = self.record(frame(3, status=pb.SessionStatusEvent(message="turn_id=current"))
                         + frame(5, node_state=pb.RtdlNodeState(plan_id="older")))
        self.assertEqual(qc["rtdl"]["unmatched_events"], 1)
        event = json.loads((self.root / "task/rtdl_events.jsonl").read_text().splitlines()[-1])
        self.assertEqual(event["plan_id"], "older")
        self.assertNotIn("turn_id", event)

    def test_truncated_frame_fails_even_at_stop(self):
        qc = self.record(frame(4, final_text="Test")[:-1])
        self.assertFalse(qc["complete"])
        self.assertIn("Truncated", qc["problems"][0]["detail"])

    def test_bad_handshake_prevents_session_creation(self):
        with self.assertRaisesRegex(RuntimeError, "acknowledge"):
            self.record(ready=b"oops")
        self.assertFalse(self.root.exists())
