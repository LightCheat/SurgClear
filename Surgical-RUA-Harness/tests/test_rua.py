"""Offline contract tests, including transport, causality and the safety boundary."""

import io
import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rua_agent.agent_loop import run_loop
from rua_agent.backends.api_backend import APIBackend
from rua_agent.backends.base import Reply, parse
from rua_agent.backends.local_backend import LocalBackend
from rua_agent.context_manager import Context
from rua_agent.safety_monitor import SafetyMonitor
from rua_agent.tool_executor import ToolExecutor
from rua_agent.tool_schema import schemas, validate
from surgical_rua_harness import ALL_TOOLS
from trajectory_collection.trajectory_schema import public


def call(name, **args):
    return Reply(
        dict(
            tool_calls=[
                dict(
                    type="function", id="test", function=dict(name=name, arguments=json.dumps(args))
                )
            ]
        ),
        dict(prompt_tokens=9, completion_tokens=2),
        "fixture",
    )


def done():
    return Reply(
        dict(content=json.dumps(dict(finish=True, status="completed", reason="fixture"))),
        {},
        "fixture",
    )


class ContractTest(unittest.TestCase):
    def test_schemas_and_units(self):
        tools = schemas()
        self.assertEqual(len(tools), 14)
        self.assertEqual({t["function"]["name"] for t in tools}, set(ALL_TOOLS))
        self.assertIn(
            "[w,x,y,z]",
            next(
                t["function"]["description"]
                for t in tools
                if t["function"]["name"] == "move_to_pose"
            ),
        )
        for name, args in [
            ("reset", {}),
            ("wait", dict(duration_s=True)),
            ("set_suction", dict(enabled=1)),
            ("move_to_pose", dict(position_m=[1, 2, 3], quaternion_wxyz=[0] * 4)),
            ("move_relative", dict(delta_m=[0.02, 0, float("nan")])),
            ("move_relative", dict(delta_m=[0.02, 0, 0], override=True)),
            ("get_robot_state", dict(oracle=True)),
        ]:
            self.assertIsNotNone(validate(name, args))
        self.assertIsNone(validate("move_to_pose", dict(position_m=[0.01, 0.02, 0.95])))

    def test_transport_uses_real_image_protocol_no_remote_access(self):
        with patch.dict(os.environ, OPENAI_API_KEY="test-only"):
            backend = APIBackend()
        messages = [dict(role="user", content="frame", image_ref="rgb/a.png")]
        answer = call("observe_scene")
        with patch.object(backend.session, "post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = dict(
                choices=[dict(message=answer.message)], usage=answer.usage
            )
            reply = backend.generate(messages, schemas(), {"rgb/a.png": b"bytes"})
        body = post.call_args.kwargs["json"]
        self.assertEqual(len(body["tools"]), 14)
        self.assertFalse(body["parallel_tool_calls"])
        self.assertTrue(
            body["messages"][0]["content"][1]["image_url"]["url"].startswith(
                "data:image/png;base64,"
            )
        )
        self.assertNotIn("test-only", json.dumps(body))
        self.assertEqual(parse(reply)["name"], "observe_scene")
        self.assertEqual(reply.usage["prompt_tokens"], 9)
        with self.assertRaises(ValueError):
            LocalBackend(url="https://example.org/v1")

    def test_no_multiple_calls_or_duplicate_arguments(self):
        reply = call("set_suction", enabled=True)
        reply.message["tool_calls"] *= 2
        with self.assertRaises(ValueError):
            parse(reply)
        x = call("wait", duration_s=1)
        x.message["tool_calls"][0]["function"]["arguments"] = '{"duration_s":1,"duration_s":30}'
        with self.assertRaises(ValueError):
            parse(x)

    def test_extreme_arguments_are_rejected_before_serialization(self):
        invalid = call("wait", duration_s=1)
        invalid.message["tool_calls"][0]["function"]["arguments"] = '{"duration_s":1e999}'
        with self.assertRaises(ValueError):
            parse(invalid)

    def test_no_auto_actions_and_model_context_is_public(self):
        backend = Mock()
        backend.generate.side_effect = [
            call("observe_scene"),
            call("detect_blood", frame_id=1),
            call("localize_blood", target_id="blood_001", frame_id=1),
            call("get_suction_state"),
            done(),
        ]
        returned = [
            dict(frame_id=1, rgb=np.zeros((4, 4, 3), np.uint8)),
            dict(frame_id=1, regions=[dict(id="blood_001", area_pixels=25)]),
            dict(position_world=[0.01, 0, 0.91]),
            dict(
                enabled=False,
                total_removed_ml=1.2,
                last_removed_ml=0.2,
                suction=dict(remaining_ml=0.6),
            ),
        ]
        invoke = Mock(side_effect=returned)
        guard = Mock(cleanup=[])
        guard.safe_end.return_value = True
        guard.after.return_value = None
        log = io.StringIO()
        metrics = run_loop(backend, invoke, guard, log, "test")
        self.assertEqual(
            [x.args[0] for x in invoke.call_args_list],
            ["observe_scene", "detect_blood", "localize_blood", "get_suction_state"],
        )
        self.assertEqual(metrics["model_tool_calls"], 4)
        self.assertEqual(metrics["model_rounds"], 5)
        self.assertEqual(metrics["input_tokens"], 36)
        self.assertEqual(metrics["output_tokens"], 8)
        self.assertNotIn("removed_ml", log.getvalue())
        self.assertNotIn("remaining_ml", log.getvalue())
        self.assertTrue(
            backend.generate.call_args_list[1].args[2]["rgb/000001.png"].startswith(b"\x89PNG")
        )

    def test_invalid_and_stale_commands_do_not_execute(self):
        invoke = Mock(
            side_effect=[
                dict(frame_id=1),
                dict(regions=[dict(id="a", area_pixels=40)]),
                dict(enabled=True),
                dict(elapsed_s=0.1, pump=True),
                dict(frame_id=2),
                dict(regions=[dict(id="a", area_pixels=40)]),
            ]
        )
        ex = ToolExecutor(invoke)

        def request(name, **args):
            return ex.execute(dict(name=name, arguments=args), 1)[0]

        self.assertEqual(request("detect_blood")["error"], "STALE_OBSERVATION")
        self.assertEqual(request("_control")["error"], "UNKNOWN_TOOL")
        request("observe_scene")
        self.assertEqual(request("localize_blood", target_id="a")["error"], "DETECTION_REQUIRED")
        request("detect_blood")
        self.assertEqual(request("localize_blood", target_id="b")["error"], "TARGET_LOST")
        request("set_suction", enabled=True)
        request("wait", duration_s=0.1)
        request("observe_scene")
        self.assertEqual(request("detect_blood", frame_id=1)["error"], "STALE_OBSERVATION")
        self.assertEqual(request("detect_blood", frame_id=2)["warning"], "NO_SUCTION_PROGRESS")
        self.assertEqual(invoke.call_count, 6)

    def test_context_drops_invalid_image(self):
        c = Context("task")
        c.append(1, dict(name="observe_scene", arguments={}), dict(frame_id=1, ok=True), b"test")
        c.append(
            2, dict(name="wait", arguments=dict(duration_s=0.1)), dict(frame_expired=True, ok=True)
        )
        self.assertEqual(c.inputs()[1], {})
        for i in range(3, 50):
            c.append(
                i, dict(name="get_tcp_pose", arguments={}), dict(ok=True, position_m=[0, 0, 1])
            )
        messages, _ = c.inputs()
        self.assertEqual(sum(x["role"] == "assistant" for x in messages), 24)
        self.assertEqual(messages[-1]["role"], "tool")

    def test_watchdog_stops_after_live_protection(self):
        robot = Mock(home_z=0.975)
        robot.scene.pump = True
        robot.check_collision.return_value = dict(unsafe=False)
        robot.get_robot_state.return_value = dict(
            suction={"enabled": True}, tcp={"position_m": [0, 0, 0.92]}, collision={"unsafe": False}
        )
        invoke = Mock()
        watchdog = SafetyMonitor(robot, invoke)
        self.assertEqual(
            watchdog.after("move_relative", dict(failure_stage="execution")), "safety_stop"
        )
        watchdog.shutdown()
        self.assertEqual(watchdog.cleanup, ["set_suction"])
        self.assertEqual(invoke.call_args.args[1], dict(enabled=False))

    def test_repeat_guard_and_single_shutdown(self):
        backend = Mock()
        backend.generate.side_effect = [call("unknown") for _ in range(8)]
        invoke = Mock()
        guard = Mock(cleanup=[])
        result = run_loop(backend, invoke, guard, io.StringIO(), "test")
        self.assertEqual(result["invalid_calls"], 3)
        self.assertEqual(result["reason"], "invalid_decisions")
        invoke.assert_not_called()
        guard.shutdown.assert_called_once()
        self.assertEqual(public(dict(oracle_decision={}, suction_ml=2)), {})
