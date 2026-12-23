"""CPU-only regression checks for the public B and D mechanisms."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

from phase128.v1.memory import Progress
from phase128.v1.state import State

POSE = {"frame": "world", "position_m": [0.02, 0, 0.9], "quaternion_wxyz": [1, 0, 0, 0]}
COLLISION = {"collision": False, "unsafe": False, "clearance_m": 0.01}


def event(
    name,
    i=1,
    *,
    dt=0,
    start=0,
    before=None,
    after=None,
    sent=True,
    decision=None,
    substep=1,
    arguments=None,
    **reply,
):
    return {
        "command": {"name": name, "arguments": arguments or {}},
        "feedback": {"ok": True, **reply},
        "executed": sent,
        "decision_id": decision or i,
        "substep_index": substep,
        "step_id": i if sent else None,
        "start_s": start,
        "end_s": start + dt,
        "frame_before": before,
        "frame_after": after,
    }


def budget(e):
    return {
        "remaining_requests": 240 - e["step_id"] if e["executed"] else 0,
        "remaining_rounds": 256 - e["decision_id"],
        "remaining_sim_s": 75 - e["end_s"],
    }


class StateTests(unittest.TestCase):
    def setUp(self):
        self.s = State()

    def test_preflight_is_not_a_new_read_of_current_collision(self):
        self.s.update_state(event("check_collision", **COLLISION))
        reject = event(
            "move_relative",
            2,
            ok=False,
            error="COLLISION_RISK",
            failure_stage="preflight",
            elapsed_s=0,
            pump=False,
            tcp=POSE,
            target=dict(POSE, position_m=[0.02, 0, 0.88881]),
            collision=True,
            unsafe=True,
            clearance_m=-0.001,
            min_clearance_m=0.009,
        )
        self.s.update_state(reject)
        self.s.update_state(event("check_collision", 3, **COLLISION))
        x = self.s.snapshot()
        self.assertTrue(x["last_query_repeated"])
        self.assertEqual(x["tcp"]["position_m"], POSE["position_m"])
        self.assertEqual(x["motion"]["min_clearance_m"], 0.009)
        self.assertFalse(x["motion"]["ok"])
        self.assertEqual(x["collision"], COLLISION)
        self.assertEqual(x["sources"]["last_rejection"]["step_id"], 2)
        self.assertIn("preflight/COLLISION_RISK", self.s.render_state())
        self.assertNotIn("0.88881", self.s.render_state())

    def test_changed_pose_invalidates_collision_accepted_prefix(self):
        self.s.update_state(
            event(
                "get_robot_state",
                tcp=POSE,
                suction={"enabled": True, "level": 0.6},
                collision=COLLISION,
            )
        )
        self.s.update_state(
            event(
                "move_to_pose",
                2,
                dt=0.5,
                ok=False,
                error="IK_FAILED",
                failure_stage="execution",
                pump=False,
                min_clearance_m=0.009,
                unsafe=True,
                clearance_m=-0.01,
            )
        )
        x = self.s.snapshot()
        self.assertFalse(x["pump_enabled"])
        self.assertEqual(x["level"], 0.6)
        self.assertIsNone(x["collision"])
        self.assertIsNone(x["tcp"])
        self.assertEqual(x["sources"]["collision"]["invalidated"], "time_advanced")
        self.s.update_state(
            event(
                "check_collision",
                3,
                start=0.5,
                ok=True,
                collision=False,
                unsafe=True,
                clearance_m=0.0002,
            )
        )
        self.assertFalse(self.s.snapshot()["last_query_repeated"])
        self.assertTrue(self.s.snapshot()["collision"]["unsafe"])

    def test_historical_query_cannot_switch_pump_or_change_tcp(self):
        self.s.update_state(event("wait", dt=0.2, elapsed_s=0.2, tcp=POSE, pump=False))
        self.s.update_state(event("set_suction", 2, start=0.2, enabled=True, level=0.4))
        self.s.update_state(
            event(
                "check_motion_status",
                3,
                start=0.2,
                elapsed_s=0.2,
                pump=False,
                tcp=dict(POSE, position_m=[9, 9, 9]),
            )
        )
        self.s.update_state(event("get_tcp_pose", 4, start=0.2, **POSE))
        x = self.s.snapshot()
        self.assertEqual(x["sources"]["pump_enabled"]["step_id"], 2)
        self.assertEqual(x["sources"]["motion"]["step_id"], 1)
        self.assertTrue(x["pump_enabled"])
        self.assertEqual(
            x["repeat_queries"],
            {"check_motion_status": 1, "get_tcp_pose": 1, "check_collision": 0},
        )

    def test_rejected_argument_does_not_create_motion(self):
        self.s.update_state(event("get_tcp_pose", **POSE))
        self.s.update_state(
            event(
                "move_relative",
                2,
                sent=False,
                ok=False,
                error="INVALID_ARGUMENTS",
                tcp=dict(POSE, position_m=[7, 7, 7]),
                pump=True,
            )
        )
        x = self.s.snapshot()
        self.assertIsNone(x["motion"])
        self.assertFalse(x["pump_enabled"])
        self.assertEqual(x["tcp"]["position_m"], POSE["position_m"])
        self.assertFalse(x["last_rejection"]["executed"])

    def test_independent_instances_no_raw_feedback_or_future_in_prompt(self):
        before = self.s.snapshot()
        a = event(
            "get_robot_state",
            tcp=deepcopy(POSE),
            suction={"enabled": False, "level": 0.7},
            collision=COLLISION,
        )
        b = deepcopy(a)
        b["feedback"]["tcp"]["future_value"] = 999
        b["feedback"]["suction"]["removed_ml"] = 999
        b["feedback"]["truth_pixels"] = 999
        b["future_events"] = [1, 2, 3]
        other = State()
        self.s.update_state(a)
        other.update_state(b)
        a["feedback"]["tcp"]["position_m"][0] = 99
        view = self.s.snapshot()
        view["tcp"]["position_m"][0] = 999
        self.assertEqual(self.s.snapshot(), other.snapshot())
        self.assertEqual(self.s.render_state(), other.render_state())
        self.assertEqual(State().snapshot(), before)
        self.assertNotIn("999", self.s.render_state())


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.p = Progress()
        self.t = 0.0
        self.i = 0
        self.f = None

    def put(self, name, *, dt=0, after="same", **kwargs):
        self.i += 1
        e = event(
            name,
            self.i,
            dt=dt,
            start=self.t,
            before=self.f,
            after=self.f if after == "same" else after,
            **kwargs,
        )
        self.t = e["end_s"]
        self.f = e["frame_after"]
        self.p.update_progress(e, budget(e))
        return self.p.snapshot()

    def detect(self, f, area):
        self.put("observe_scene", after=f, frame_id=f)
        return self.put("detect_blood", frame_id=f, visible_pixels=area)

    def pump(self, advance=0.1):
        self.put("set_suction", enabled=True, after=None, frame_expired=True)
        if advance:
            self.put("wait", dt=advance, elapsed_s=advance, pump=True)
        self.put("set_suction", enabled=False, after=None, frame_expired=True)

    def test_composite_order_same_decision_separate_requests(self):
        a = event("observe_scene", 1, after=1, frame_id=1)
        b = event(
            "detect_blood",
            2,
            before=1,
            after=1,
            frame_id=1,
            visible_pixels=108,
            decision=1,
            substep=2,
        )
        for e in (a, b):
            self.p.update_progress(e, budget(e))
        x = self.p.snapshot()
        self.assertEqual(x["remaining_requests"], 238)
        self.assertEqual(x["remaining_rounds"], 255)
        self.assertEqual(x["sources"]["current_visible_pixels"]["substep_index"], 2)
        self.assertEqual(x["recent_visible_pixels"][0]["observe"]["step_id"], 1)
        self.assertEqual(x["recent_visible_pixels"][0]["detect"]["step_id"], 2)
        self.assertFalse(x["fresh_visual_review"])

    def test_stale_request_versus_expired_frame(self):
        self.detect(1, 100)
        bad = self.put(
            "detect_blood",
            arguments={"frame_id": 222},
            sent=False,
            ok=False,
            error="STALE_OBSERVATION",
        )
        self.assertEqual(bad["current_visible_pixels"], 100)
        wait = self.put(
            "wait", dt=0.5, after=None, elapsed_s=0.5, pump=False, frame_expired=True
        )
        self.assertIsNone(wait["current_visible_pixels"])
        self.assertEqual(wait["initial_visible_pixels"], 100)
        self.assertEqual(wait["recent_visible_pixels"][0]["frame_id"], 1)
        self.assertEqual(
            wait["sources"]["current_visible_pixels"]["invalidated"], "time_advanced"
        )
        stale = self.put(
            "detect_blood", after=None, ok=False, sent=False, error="STALE_OBSERVATION"
        )
        self.assertIsNone(stale["current_visible_pixels"])

    def test_no_improvement_requires_pump_time_and_distinct_comparable_frames(self):
        self.pump()
        self.assertEqual(self.detect(1, 100)["consecutive_no_improvement"], 0)
        self.pump(0)
        self.assertEqual(self.detect(2, 100)["consecutive_no_improvement"], 0)
        self.pump()
        self.assertEqual(self.detect(3, 98)["consecutive_no_improvement"], 1)
        again = self.put("detect_blood", frame_id=3, visible_pixels=98)
        self.assertEqual(again["consecutive_no_improvement"], 1)
        self.assertEqual(self.detect(4, 98)["consecutive_no_improvement"], 1)
        self.pump()
        failed = self.put("observe_scene", after=None, ok=False)
        self.assertEqual(failed["consecutive_no_improvement"], 1)
        self.assertEqual(self.detect(5, 99)["consecutive_no_improvement"], 2)
        self.pump()
        x = self.detect(6, 20)
        self.assertEqual(x["consecutive_no_improvement"], 0)
        self.assertEqual([m["frame_id"] for m in x["recent_visible_pixels"]], [4, 5, 6])
        self.assertEqual(x["initial_visible_pixels"], 100)

    def test_review_requires_new_successful_capture_and_matching_detection(self):
        self.detect(1, 100)
        self.pump()
        self.put("observe_scene", after=2, frame_id=2)
        for args in [
            {"frame_id": 1},
            {"frame_id": 2, "timestamp": 0.2},
            {"frame_id": 2, "arguments": {"frame_id": 1}},
            {"frame_id": 2, "ok": False},
        ]:
            x = self.put("detect_blood", visible_pixels=0, **args)
            self.assertFalse(x["fresh_visual_review"])
            self.assertIsNone(x["current_visible_pixels"])
        x = self.put("detect_blood", frame_id=2, visible_pixels=0, timestamp=0.1)
        self.assertTrue(x["fresh_visual_review"])
        self.assertEqual(x["review_frame"], 2)
        self.assertEqual(x["current_visible_pixels"], 0)
        self.assertNotIn("达标", self.p.render_progress())
        for _ in range(30):
            self.put("check_motion_status", pump=True, elapsed_s=0.7)
        self.assertIn("复查帧2", self.p.render_progress(compact=True))
        x = self.put("retreat", dt=0.5, pump=False, after=None)
        self.assertTrue(x["fresh_visual_review"])
        self.assertIsNone(x["current_visible_pixels"])
        self.assertTrue(x["retreated"])
        x = self.put("set_suction", enabled=True)
        self.assertFalse(x["fresh_visual_review"])
        self.assertFalse(x["retreated"])
        self.assertIsNone(x["review_frame"])
        self.assertIn("泵开@", self.p.render_progress())
        self.assertNotIn("泵开@", self.p.render_progress(with_state=True))

    def test_reentry_and_failed_retreat(self):
        self.put("retreat", dt=0.1, pump=False)
        x = self.put(
            "move_relative",
            ok=False,
            elapsed_s=0,
            pump=False,
            failure_stage="preflight",
        )
        self.assertTrue(x["retreated"])
        self.assertFalse(self.put("move_relative", dt=0.01, pump=False)["retreated"])
        self.assertFalse(self.put("retreat", ok=False, pump=False)["retreated"])

    def test_preclose_view_and_automatic_retreat_cannot_create_progress(self):
        self.detect(1, 100)
        self.put("set_suction", enabled=True, after=None)
        self.detect(2, 100)
        self.put("retreat", dt=1, pump=False, after=None)
        x = self.put("detect_blood", frame_id=2, visible_pixels=100, after=2)
        self.assertFalse(x["fresh_visual_review"])
        self.assertEqual(self.detect(3, 100)["consecutive_no_improvement"], 0)
        self.assertTrue(self.p.snapshot()["fresh_visual_review"])

    def test_hidden_values_and_later_turns_do_not_modify_earlier_evidence(self):
        self.detect(1, 123)
        old = self.p.snapshot()
        old_text = json.dumps(old)
        self.pump()
        self.detect(2, 0)
        self.assertEqual(json.dumps(old), old_text)
        fresh = Progress()
        fresh.update_progress(
            event("observe_scene", frame_id=1, after=1), budget(event("observe_scene"))
        )
        extra = event(
            "detect_blood",
            2,
            before=1,
            after=1,
            frame_id=1,
            visible_pixels=123,
            truth_pixels=0,
            remaining_ml=100,
            oracle_decision="completed",
        )
        fresh.update_progress(extra, budget(extra))
        self.assertEqual(old, fresh.snapshot())
        self.assertEqual(Progress().snapshot()["recent_visible_pixels"], [])


class HistoricPrefixTests(unittest.TestCase):
    def test_cropped_qwen_context_retains_state_and_progress(self):
        from phase128.v1.common import lines
        from phase128.v1.policy import CAP, make
        from phase128.v1.probes import historic, ingest

        root = historic(12630000)
        agent = make(root, "E")
        requests = 0
        for row in lines(root / "interactions.jsonl"):
            requests = ingest(agent, row, requests)
            if row["round"] == 33:
                break
        prompt = agent.prompt()
        audit = agent.audit
        self.assertLess(audit["retained_turns"], audit["history_turns"])
        self.assertLessEqual(agent.length(prompt), CAP)
        self.assertEqual(prompt[-2:], agent.history[-1].pair())
        rendered = agent.enc.render(prompt, True)
        self.assertIn("preflight/INSUFFICIENT_CLEARANCE", rendered)
        self.assertIn("复查帧2", rendered)
        self.assertIn("1/465", rendered)
        self.assertNotIn("rgb/", rendered)
        self.assertEqual(audit["progress"]["current_visible_pixels"], None)
        self.assertEqual(audit["state"]["sources"]["tcp"]["step_id"], 33)

    def test_public_prefix_rejection_and_visual_retention(self):
        # Fixed short public prefix from the authorized A ledger.
        folder = (
            Path(__file__).resolve().parents[3]
            / "outputs/phase12_6/v1/development/new/R1/12630000"
        )
        s, p = State(), Progress()
        with (folder / "interactions.jsonl").open() as src:
            for i, line in enumerate(src, 1):
                x = json.loads(line)
                e = {
                    k: x[k]
                    for k in (
                        "command",
                        "feedback",
                        "executed",
                        "frame_before",
                        "frame_after",
                        "start_s",
                        "end_s",
                    )
                }
                e.update(decision_id=i, substep_index=1, step_id=x["step"])
                s.update_state(e)
                p.update_progress(e, budget(e))
                if i == 33:
                    break
        self.assertEqual(s.snapshot()["sources"]["collision"]["step_id"], 31)
        self.assertEqual(s.snapshot()["last_rejection"]["failure_stage"], "preflight")
        self.assertEqual(p.snapshot()["initial_visible_pixels"], 465)
        self.assertIsNone(p.snapshot()["current_visible_pixels"])
        self.assertEqual(p.snapshot()["review_frame"], 2)
        self.assertTrue(p.snapshot()["fresh_visual_review"])
        self.assertFalse(p.snapshot()["retreated"])
        self.assertEqual(p.snapshot()["remaining_requests"], 207)


if __name__ == "__main__":
    unittest.main()
