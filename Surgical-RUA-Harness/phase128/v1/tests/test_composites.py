"""CPU-only Phase 12.8 tests. No scene, model generation or CUDA objects."""

import json
import math
import unittest
from copy import deepcopy

import numpy as np

from phase128.v1.composites import run
from phase128.v1.schema import NAMES, tools, validate
from rua_agent.tool_executor import ToolExecutor
from rua_agent.tool_schema import schemas
from rua_agent.tool_schema import validate as atomic_validate
from trajectory_collection.trajectory_schema import public


def cmd(name, **arguments):
    return {"name": name, "arguments": arguments}


OBS = cmd("observe_and_detect")
MOVE = cmd("move_and_report", mode="absolute", position_m=[0, 0.03, 0.92])
REL = cmd("move_and_report", mode="relative", delta_m=[0.001, 0, -0.005])
TIMED = cmd("suction_for_duration", duration_s=0.6)
HOME = cmd("retreat_and_verify")


class Calls:
    def __init__(self, *, fail=0, stop=0, raises=0):
        self.calls = []
        self.pump = False
        self.fail, self.stop, self.raises = fail, stop, raises

    def __call__(self, atom, source="composite"):
        name, args = atom["name"], atom["arguments"]
        if atomic_validate(name, args):
            raise AssertionError(atom)
        self.calls.append((source, atom))
        i = len(self.calls)
        if i == self.raises:
            raise RuntimeError("host error")
        data = {"ok": i != self.fail}
        if not data["ok"]:
            data.update(error="REJECTED", failure_stage="preflight")
        if name == "observe_scene":
            data.update(frame_id=37, timestamp=0.5)
        if name == "detect_blood":
            data.update(frame_id=args["frame_id"], regions=[], timestamp=0.5)
        if name == "set_suction":
            if data["ok"]:
                self.pump = args["enabled"]
            data.update(enabled=self.pump, level=0.4)
        if name == "get_suction_state":
            data.update(enabled=self.pump, level=0.4)
        if name == "retreat":
            self.pump = False
        if name in ("wait", "retreat", "move_relative", "move_to_pose"):
            data.update(
                pump=self.pump,
                elapsed_s=args.get("duration_s", 0.0),
                tcp={"position_m": [0.01, 0.03, 0.95], "quaternion_wxyz": [1, 0, 0, 0]},
            )
        return data, "safety_stop" if i == self.stop else None


def dispatch(command, call, *, requests=3, seconds=10.0, pump=False):
    return run(
        command,
        call,
        remaining_requests=requests,
        remaining_sim_s=seconds,
        pump_enabled=pump,
    )


class CompositeTests(unittest.TestCase):
    def test_registry_isolation_and_defaults(self):
        twelve_eight = tools(True)
        self.assertEqual(twelve_eight[:14], schemas())
        self.assertEqual(tuple(f["function"]["name"] for f in twelve_eight[14:]), NAMES)
        self.assertEqual(len({f["function"]["name"] for f in twelve_eight}), 18)
        self.assertEqual(tools(False), schemas())
        for action in OBS, MOVE, REL, TIMED, HOME:
            name, args = action.values()
            self.assertIsNone(validate(name, args))
            self.assertEqual(validate(name, args, enabled=False), "UNKNOWN_TOOL")
            self.assertEqual(atomic_validate(name, args), "UNKNOWN_TOOL")
        self.assertIsNone(validate("move_relative", {"delta_m": [0, 0, 0.1]}))
        p = twelve_eight[15]["function"]["parameters"]["properties"]
        self.assertEqual(p["speed_m_s"]["default"], 0.055)
        self.assertEqual(p["speed_m_s"]["maximum"], 0.08)
        p["speed_m_s"]["default"] = 99
        twelve_eight[1]["function"].clear()
        self.assertEqual(tools(False), schemas())
        self.assertEqual(
            tools(True)[15]["function"]["parameters"]["properties"]["speed_m_s"][
                "default"
            ],
            0.055,
        )

    def test_no_recursive_or_partial_expansion_of_bad_arguments(self):
        for command in (
            None,
            {"name": []},
            {"name": "observe_and_detect", "arguments": None},
            cmd("wait", duration_s=0.5),
            cmd("missing"),
            cmd("observe_and_detect", frame_id=5),
            cmd("retreat_and_verify", speed_m_s=0.081),
            cmd("retreat_and_verify", mode=HOME),
            cmd("move_and_report", position_m=[0, 0, 0.9]),
            cmd("move_and_report", mode=[]),
            cmd("move_and_report", mode="absolute", delta_m=[0, 0.01, 0]),
            cmd(
                "move_and_report",
                mode="absolute",
                position_m=[1, 0, 0],
                delta_m=[0, 0, 0.1],
            ),
            cmd(
                "move_and_report",
                mode="absolute",
                position_m=[0, 0, 0.9],
                quaternion_wxyz=[0] * 4,
            ),
            cmd(
                "move_and_report",
                mode="relative",
                delta_m=[0, 0, 0],
                quaternion_wxyz=[1, 0, 0, 0],
            ),
            cmd("move_and_report", mode="relative", delta_m=[0, 0, math.nan]),
            cmd("move_and_report", mode="relative", delta_m=[0, 0, True]),
            cmd("move_and_report", mode="relative", delta_m=[0, 0.1]),
            cmd("move_and_report", mode="relative", delta_m=[0, 0.1, 0], speed_m_s=0),
            cmd("suction_for_duration", duration_s=0.5, level=0.7),
            *[
                cmd("suction_for_duration", duration_s=t)
                for t in (0.001, True, "3", math.inf, math.nan)
            ],
        ):
            with self.subTest(command=command):
                call = Calls()
                out = dispatch(command, call)
                self.assertFalse(out["legal"])
                self.assertEqual(out["actual"], [])
                self.assertFalse(call.calls)
                self.assertIn("error", out["feedback"])
                json.dumps(out, allow_nan=False)

    def test_reserves_full_requests_and_time_without_sending(self):
        for command, n in ((OBS, 2), (MOVE, 3), (REL, 3), (TIMED, 3), (HOME, 3)):
            with self.subTest(command=command):
                call = Calls()
                out = dispatch(command, call, requests=n - 1)
                self.assertFalse(out["legal"])
                self.assertEqual(out["skipped"], out["plan"])
                self.assertEqual(out["feedback"]["error"], "INSUFFICIENT_REQUESTS")
                self.assertFalse(call.calls)
                self.assertEqual(out["actual"], [])
                self.assertEqual(max(1, len(out["actual"])), 1)
                out = dispatch(command, call, requests=n)
                self.assertTrue(out["feedback"]["ok"])
                self.assertEqual(len(out["actual"]), n)
        for command, seconds in (
            (TIMED, 0.598),
            (TIMED, 0.6),
            (TIMED, math.nan),
            (MOVE, 0.002),
            (REL, 0.02),
            (HOME, 0.009),
        ):
            call = Calls()
            out = dispatch(command, call, seconds=seconds)
            self.assertEqual(out["feedback"]["error"], "INSUFFICIENT_SIM_TIME")
            self.assertFalse(call.calls)
        # At exactly .600 s the original controller force-disarms. Leave a
        # .002 s tick so the last explicit set_suction(False) can be accepted.
        self.assertTrue(dispatch(TIMED, Calls(), seconds=0.602)["feedback"]["ok"])
        self.assertTrue(
            dispatch(
                cmd("suction_for_duration", duration_s=0.002), Calls(), seconds=0.004
            )["feedback"]["ok"]
        )

    def test_frames_from_executor_only_and_one_public_image(self):
        images = []

        def invoke(name, args, metadata):
            if name == "observe_scene":
                return {
                    "frame_id": 7,
                    "timestamp": 0.1,
                    "rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                }
            self.assertEqual((name, args), ("detect_blood", {"frame_id": 7}))
            return {
                "frame_id": 7,
                "timestamp": 0.1,
                "mask": np.zeros((2, 2), dtype=np.uint8),
                "regions": [{"id": "blood_101", "area_pixels": 8, "confidence": 0.7}],
                "truth_pixels": 184,
                "volume_ml": 1.0,
            }

        executor = ToolExecutor(invoke)
        executor.observation.frame = 6
        executor.observation.pumped_since_view = True
        executor.observation.area = 8

        def subcall(atom, source):
            feedback, rgb, sent = executor.execute(atom, 4)
            self.assertTrue(sent)
            if rgb is not None:
                images.append(rgb)
            return feedback, None

        out = dispatch(OBS, subcall)
        self.assertTrue(out["feedback"]["ok"])
        self.assertEqual(len(images), 1)
        self.assertTrue(images[0].startswith(b"\x89PNG"))
        self.assertEqual(out["actual"][1]["arguments"], {"frame_id": 7})
        self.assertEqual(out["plan"], out["actual"])
        self.assertEqual(executor.observation.frame, 7)
        self.assertEqual(out["feedback"]["results"][1]["visible_pixels"], 8)
        self.assertEqual(
            out["feedback"]["results"][1]["warning"], "NO_SUCTION_PROGRESS"
        )
        self.assertEqual(public(out), out)
        json.dumps(out, allow_nan=False)

    def test_frame_failure_stops_and_keeps_prefix(self):
        for invalid in [None, 0, "", True, -1]:

            def callback(atom, source, invalid=invalid):
                self.assertEqual(atom, cmd("observe_scene"))
                return {"ok": True, "frame_id": invalid}, None

            out = dispatch(OBS, callback)
            self.assertEqual(len(out["actual"]), 1)
            self.assertEqual(out["skipped"][0]["name"], "detect_blood")
            self.assertEqual(out["feedback"]["error"], "INVALID_FRAME")

        def mismatch(atom, source):
            return {
                "ok": True,
                "frame_id": (18 if atom["name"] == "observe_scene" else 19),
            }, None

        out = dispatch(OBS, mismatch)
        self.assertEqual(out["feedback"]["error"], "STALE_OBSERVATION")
        self.assertEqual(out["feedback"]["failed_substep"], 2)
        self.assertEqual(len(out["actual"]), 2)

    def test_exact_motion_arguments_and_default_speed_omitted(self):
        for command, name in [
            (MOVE, "move_to_pose"),
            (REL, "move_relative"),
            (
                cmd(
                    "move_and_report",
                    mode="absolute",
                    speed_m_s=0.002,
                    position_m=[0, 0.03, 0.92],
                    quaternion_wxyz=[1.0, 0.0, 0.0, 0.0],
                ),
                "move_to_pose",
            ),
            (
                cmd(
                    "move_and_report",
                    mode="relative",
                    speed_m_s=0.08,
                    delta_m=[0.002, 0.0, -0.001],
                ),
                "move_relative",
            ),
        ]:
            call = Calls()
            old = deepcopy(command)
            out = dispatch(command, call)
            self.assertEqual(command, old)
            p = deepcopy(command["arguments"])
            p.pop("mode")
            self.assertEqual(
                out["plan"],
                [cmd(name, **p), cmd("check_motion_status"), cmd("check_collision")],
            )
            self.assertEqual(out["actual"], out["plan"])
            self.assertEqual(out["skipped"], [])
            self.assertTrue(out["feedback"]["ok"])

    def test_reject_preserves_measured_pose_and_stops(self):
        out = dispatch(MOVE, Calls(fail=1))
        fb = out["feedback"]
        self.assertTrue(out["legal"])
        self.assertFalse(fb["ok"])
        self.assertEqual(fb["results"][0]["tcp"]["position_m"][2], 0.95)
        self.assertEqual(fb["failed_tool"], "move_to_pose")
        self.assertEqual(fb["error"], "REJECTED")
        self.assertIsNone(out["stop"])
        self.assertEqual(
            out["skipped"], [cmd("check_motion_status"), cmd("check_collision")]
        )
        self.assertEqual(len(out["actual"]), 1)

    def test_halt_after_any_substep(self):
        for command in (OBS, MOVE, REL, HOME):
            for j in range(1, (3 if command == OBS else 4)):
                for fault in ("fail", "stop"):
                    with self.subTest(cmd=command, step=j, fault=fault):
                        out = dispatch(command, Calls(**{fault: j}))
                        self.assertFalse(out["feedback"]["ok"])
                        self.assertEqual(out["feedback"]["failed_substep"], j)
                        self.assertEqual(out["actual"], out["plan"][:j])
                        self.assertEqual(out["skipped"], out["plan"][j:])
                        self.assertEqual(
                            out["stop"], "safety_stop" if fault == "stop" else None
                        )

    def test_retreat_does_not_visual_review_or_finish(self):
        out = dispatch(cmd("retreat_and_verify", speed_m_s=0.04), Calls())
        self.assertEqual(
            out["actual"],
            [
                cmd("retreat", speed_m_s=0.04),
                cmd("get_suction_state"),
                cmd("check_collision"),
            ],
        )
        self.assertNotIn("finish", out["feedback"])
        self.assertTrue(out["feedback"]["ok"])

    def test_suction_precondition_known_off_only(self):
        for state, error in [
            (True, "PUMP_ALREADY_ON"),
            (None, "PUMP_NOT_CONFIRMED_OFF"),
        ]:
            call = Calls()
            out = dispatch(TIMED, call, pump=state)
            self.assertEqual(out["feedback"]["error"], error)
            self.assertFalse(out["legal"])
            self.assertFalse(call.calls)

    def test_timed_normal_off_model_explicit(self):
        call = Calls()
        out = dispatch(TIMED, call)
        self.assertEqual(
            out["actual"],
            [
                cmd("set_suction", enabled=True),
                cmd("wait", duration_s=0.6),
                cmd("set_suction", enabled=False),
            ],
        )
        self.assertEqual(out["plan"], out["actual"])
        self.assertEqual([src for src, _ in call.calls], ["composite"] * 3)
        self.assertFalse(out["emergency"])
        self.assertFalse(call.pump)
        self.assertTrue(out["feedback"]["ok"])

    def test_disarm_after_wait_failure_or_stop(self):
        for fault in ({"fail": 2}, {"stop": 1}, {"stop": 2}):
            call = Calls(**fault)
            out = dispatch(TIMED, call)
            self.assertEqual(out["stop"], "safety_stop")
            self.assertTrue(out["emergency"])
            self.assertEqual(
                call.calls[-1], ("emergency", cmd("set_suction", enabled=False))
            )
            self.assertFalse(call.pump)
            self.assertFalse(out["feedback"]["ok"])
            self.assertLessEqual(len(out["actual"]), 3)
            self.assertEqual(out["actual"], [x[1] for x in call.calls])
            self.assertEqual(out["skipped"][-1], cmd("set_suction", enabled=False))

    def test_controller_disarms_on_rollback_no_double_charge(self):
        def callback(atom, source):
            if atom["name"] == "set_suction":
                self.assertTrue(atom["arguments"]["enabled"])
                return {"ok": True, "enabled": True}, None
            return {
                "ok": False,
                "pump": False,
                "code": "collision",
                "error": "COLLISION_RISK",
                "failure_stage": "execution",
            }, "safety_stop"

        out = dispatch(TIMED, callback)
        self.assertEqual(out["stop"], "safety_stop")
        self.assertTrue(out["emergency"])
        self.assertFalse(out["feedback"]["ok"])
        self.assertEqual(out["feedback"]["failed_substep"], 2)
        self.assertEqual(len(out["actual"]), 2)
        self.assertEqual(out["skipped"], [cmd("set_suction", enabled=False)])

    def test_open_rejection_no_wait_no_retry(self):
        out = dispatch(TIMED, Calls(fail=1))
        self.assertEqual(len(out["actual"]), 1)
        self.assertFalse(out["emergency"])
        self.assertEqual(out["feedback"]["failed_tool"], "set_suction")

    def test_final_disarm_failure_forces_stop_no_fourth_request(self):
        # The host watchdog in rollout.finally disarms after the pre-cleanup score.
        call = Calls(fail=3)
        out = dispatch(TIMED, call)
        self.assertEqual(out["stop"], "safety_stop")
        self.assertTrue(out["emergency"])
        self.assertFalse(out["feedback"]["ok"])
        self.assertEqual(len(call.calls), 3)
        self.assertTrue(call.pump)

    def test_host_exception_disarms_before_reraise(self):
        call = Calls(raises=2)
        with self.assertRaisesRegex(RuntimeError, "host error"):
            dispatch(TIMED, call)
        self.assertEqual(
            call.calls[-1], ("emergency", cmd("set_suction", enabled=False))
        )
        self.assertFalse(call.pump)
        self.assertEqual(len(call.calls), 3)
