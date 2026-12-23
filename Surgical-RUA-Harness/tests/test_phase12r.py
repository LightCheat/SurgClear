"""Offline tests of the new detector, scene partition and supervision boundary."""

import unittest

import numpy as np

from training.phase12r.batch import similar
from training.phase12r.collect import QUOTAS
from training.phase12r.safety import engine
from training.phase12r.split import assign
from training.phase12r.windows import Windows
from training.sft.data_validator import verify_messages
from training.sft.trajectory_converter import Turn


class SignedSurfaceTest(unittest.TestCase):
    def setUp(self):
        self.lib = engine()
        self.s = self.lib.create()
        self.addCleanup(self.lib.discard, self.s)
        a = np.array([[-0.04, -0.04, 0], [0.04, -0.04, 0], [0, 0.04, 0]], np.float64)
        faces = np.array([[0, 1, 2]], np.int32)
        self.lib.triangles(self.s, 1, a.ctypes.data, faces.ctypes.data, 1)
        box = np.array([0, 0, 0, 0.003, 0.003, 0.01], np.float64)
        self.lib.part(self.s, 0, 1, box.ctypes.data, 0.003, 0.01, 0.011)
        self.lib.build(self.s)
        self.lib.reset(self.s)

    def query(self, z):
        pos = np.array([0, 0, z], np.float64)
        rot = np.eye(3)
        out = np.empty(7)
        self.lib.query(self.s, pos.ctypes.data, rot.ctypes.data, out.ctypes.data)
        return out

    def test_substep_jump(self):
        self.assertGreater(self.query(0.015)[0], 0)
        result = self.query(-0.015)
        self.assertGreater(result[0], 0)
        self.assertLess(result[1], 0)

    def test_signed_cap(self):
        for gap in (0.003, 0.0, -0.0008):
            a, _, u, _, _, uncertain, _ = self.query(0.01 + gap)
            self.assertFalse(uncertain)
            self.assertLessEqual(a, gap + 1e-10)
            self.assertGreaterEqual(u, gap - 1e-10)
            self.assertLessEqual(u - a, 1e-6)


class Boundaries(unittest.TestCase):
    def test_split_stratified(self):
        data = [
            dict(category=k, seed=i, operations=i // 5, calls=2 * i)
            for k, n in QUOTAS.items()
            for i in range(n)
        ]
        assign(data, 42012)
        self.assertEqual(sum(e["split"] == "train" for e in data), 80)
        a = [e["split"] for e in data]
        assign(data[::-1], 42012)
        self.assertEqual(a, [e["split"] for e in data])
        for k, n in QUOTAS.items():
            self.assertEqual(
                sum(r["category"] == k and r["split"] == "validation" for r in data), n // 5
            )

    def test_duplicate_independent_of_source_order(self):
        x = np.array([[0.04, 0.01, 0.95], [0.05, -0.06, 0.93]])
        self.assertEqual(similar(x, x[::-1]), 0.0)
        self.assertGreater(similar(x, x + 0.01), 0.002)
        self.assertTrue(np.isinf(similar(x, x[:1])))

    def test_history_only(self):
        w = object.__new__(Windows)
        w._sizes = lambda x: 20
        w.prefix = 0
        first = Turn(
            dict(name="get_tcp_pose", arguments={}),
            dict(ok=True, position_m=[0.0, 0.0, 0.97]),
            None,
        )
        h = w.context([first])
        self.assertEqual(h[-1]["role"], "tool")
        self.assertNotIn("move_to_pose", str(h[2:]))
        self.assertEqual(verify_messages(h + [first.pair()[0]]), "get_tcp_pose")

    def test_stale_reply_not_a_label(self):
        t = Turn(
            dict(name="detect_blood", arguments={"frame_id": 4}),
            dict(ok=False, error="STALE_OBSERVATION"),
            None,
        )
        self.assertIn("STALE_OBSERVATION", t.pair()[-1]["content"])
        self.assertNotIn("error", t.pair()[0])
