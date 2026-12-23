"""Only the same public projection accepted by the online state machine."""

from copy import deepcopy
import math
import unittest

from phase1281.v1.signals import Tracker


def event(name, args=None, frame=None, **feedback):
    return dict(
        command=dict(name=name, arguments=args or {}),
        executed=True,
        feedback=dict({"ok": True}, **feedback),
        frame_before=frame,
        frame_after=frame,
    )


def loc(target="a", frame=1):
    return event(
        "localize_blood",
        {"target_id": target, "frame_id": frame},
        frame,
        frame_id=frame,
        target_id=target,
    )


def reject(dx=0.01, stage="preflight", measured=True):
    e = event(
        "move_relative",
        {"delta_m": [dx, 0, 0]},
        ok=False,
        pump=False,
        error="INSUFFICIENT_CLEARANCE",
        failure_stage=stage,
    )
    if measured:
        e["feedback"]["tcp"] = dict(
            position_m=[0, 0, 0.2], quaternion_wxyz=[1, 0, 0, 0]
        )
    return e


def track(*events):
    t = Tracker()
    for e in events:
        t.update(e)
    return t


class SignalTests(unittest.TestCase):
    def test_refusals_12_inclusive_terminal_first(self):
        query = event("check_collision")
        for gap in (10, 11):
            t = track(reject(), *([query] * gap))
            self.assertIsNone(t.k)
            self.assertEqual(t.render("D2", 1, 1), "")
            t.update(reject(0.02, stage="validation"))
            self.assertEqual(t.k, 12 if gap == 10 else None)
        t = track(reject())
        t.update(reject(), terminal=True)
        self.assertIsNone(t.k)
        self.assertEqual(t.render("D2", 0, 0), "")

    def test_only_executed_validation_preflight(self):
        no = reject()
        no["executed"] = False
        echo = reject()
        echo["command"]["name"] = "check_motion_status"
        t = track(reject(), no, echo, reject(stage="execution"))
        self.assertIsNone(t.k)
        self.assertEqual(t.snapshot()["rejected"], [1])

    def test_cycle_boundaries_and_resets(self):
        for n in range(1, 10):
            run = [loc(str(i)) for i in range(n)]
            t = track(*run, *run[:-1])
            self.assertIsNone(t.k)
            t.update(run[-1])
            self.assertEqual(t.kind, f"L{n}" if n <= 8 else None)
        for e in (
            loc(frame=2),
            event("check_collision"),
            dict(loc(), executed=False),
            dict(loc(), frame_before=None),
            dict(loc(), frame_after=None),
            dict(loc(), feedback={"ok": False, "frame_id": 1}),
        ):
            t = track(loc(), e, loc())
            self.assertIsNone(t.k)
        t = track(loc("a", 1), loc("b", 2), loc("a", 1), loc("b", 2))
        self.assertIsNone(t.k)

    def test_cycle_canonical_all_arguments_and_period_min(self):
        a = loc()
        b = loc()
        b["command"]["arguments"] = {"frame_id": 1, "target_id": "a"}
        c = deepcopy(b)
        c["command"]["arguments"]["sample_count"] = 1
        self.assertEqual(track(a, b).k, 2)
        self.assertIsNone(track(a, c).k)
        self.assertEqual(track(a, b, a, b).snapshot()["cycle"], 1)
        t = track(a, b, event("check_collision"))
        self.assertEqual(t.kind, "L1")
        self.assertIsNone(t.snapshot()["cycle"])
        self.assertTrue(t.render("D1", 30, 30))

    def test_geometry_cross_mode_sign_and_thresholds(self):
        for dx, angle, match in [
            (0, 0, True),
            (0.00049, 0.49, True),
            (0.00051, 0, False),
            (0, 0.51, False),
        ]:
            a, b = reject(), reject()
            half = math.radians(angle) / 2
            b["command"] = dict(
                name="move_to_pose",
                arguments=dict(
                    position_m=[0.01 + dx, 0, 0.2],
                    quaternion_wxyz=[-math.cos(half), -math.sin(half), 0, 0],
                ),
            )
            t = track(a, b)
            self.assertIs(t.last["repeated"], match)
        self.assertIsNone(
            track(reject(measured=False), reject(measured=False)).last["repeated"]
        )
        self.assertIsNone(track(reject(), reject(float("nan"))).last["repeated"])

    def test_epoch_change_invalidates_equivalence_only(self):
        for change in [
            loc(),
            event("set_suction", enabled=True),
            event("get_tcp_pose", position_m=[1, 1, 0.1], quaternion_wxyz=[1, 0, 0, 0]),
            event("observe_scene", frame_id=2, frame=2),
            dict(event("wait", pump=False), start_s=0.0, end_s=1.0),
        ]:
            t = track(reject(), reject(), change)
            self.assertIn("已失效", t.render("D1", 1, 1))
            t.update(reject())
            self.assertIsNone(t.last["repeated"])
            self.assertEqual(t.k, 2)

    def test_review_age_and_pump_cycle(self):
        t = track(
            reject(),
            reject(),
            event("set_suction", enabled=True),
            event("set_suction", enabled=False),
            event("retreat", pump=False),
            event("observe_scene", frame=3, frame_id=3),
            event("detect_blood", frame=3, frame_id=3, visible_pixels=123),
        )
        s = t.snapshot()
        self.assertEqual(
            (s["opened"], s["closed"], s["retreat"], s["last_detection"]), (3, 4, 5, 7)
        )
        self.assertTrue(s["review"] and s["valid"])
        t.update(event("detect_blood", frame=3, frame_id=3, visible_pixels=100))
        self.assertEqual(t.snapshot()["last_detection"], 7)
        t.update(event("observe_scene", frame=4, frame_id=4))
        t.update(event("detect_blood", frame=4, frame_id=4, visible_pixels=13))
        self.assertEqual(t.snapshot()["trend"], "减")
        t.update(dict(event("move_relative", pump=False), start_s=0.0, end_s=0.1))
        s = t.snapshot()
        self.assertIsNone(s["trend"])
        self.assertFalse(s["valid"])
        self.assertTrue(s["review"])
        self.assertEqual(s["last_motion"], 11)
        t.update(event("set_suction", enabled=True))
        s = t.snapshot()
        self.assertFalse(s["review"])
        self.assertIsNone(s["retreat"])
        self.assertIsNone(s["closed"])

    def test_missing_matching_capture(self):
        for b in (
            dict(
                event("detect_blood", frame=1, frame_id=1, visible_pixels=3),
                start_s=1.0,
                end_s=1.0,
            ),
            event("detect_blood", frame=1, frame_id=2, visible_pixels=3),
            event("detect_blood", frame=1, frame_id=1, visible_pixels=3, ok=False),
        ):
            t = track(
                event("set_suction", enabled=True),
                event("set_suction", enabled=False),
                event("observe_scene", frame=1, frame_id=1),
                b,
            )
            self.assertFalse(t.snapshot()["review"])

    def test_future_hidden_fields_and_group_isolation(self):
        hidden = dict(sucked=8, seed=8888, strict=True, next_action="completed")
        a = track(reject(), reject())
        b = track(dict(reject(), **hidden), dict(reject(), **hidden))
        self.assertEqual(a.snapshot(), b.snapshot())
        atext = a.render("D2", 20, 50, True)
        self.assertEqual(atext, b.render("D2", 20, 50, True))
        for n in ("A", "D"):
            self.assertFalse(a.render(n, 1, 1))
        for q, r in ((12, 60), (60, 12), (13, 18)):
            self.assertEqual("预算紧张" in a.render("D2", q, r), min(q, r) <= 12)
            self.assertNotIn("预算紧张", a.render("D1", q, r))
        snap = b.snapshot()
        b.update(event("move_relative", pump=False))
        self.assertEqual(snap, a.snapshot())
        self.assertEqual(atext, a.render("D2", 20, 50, True))
        self.assertNotIn("completed", atext)
