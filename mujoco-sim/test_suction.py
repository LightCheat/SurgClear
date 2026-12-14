"""No personal assets or display required. Run via unittest discover -s mujoco-sim."""
import csv
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from suction_capture import Capture
from suction_grid import GridScene
from suction_particles import VirtualScene
from suction_state import GridBlood, VirtualBlood, withdraw


class SuctionStateTests(unittest.TestCase):
    def test_capped_weighting(self):
        # The small cell saturates, its unused allocation goes to the others.
        volume = np.array([.01, .5, .5, .5])
        weights = np.array([1., .75, .25, 0.])
        np.testing.assert_allclose(withdraw(volume, weights, .21), [.01, .15, .05, 0])
        np.testing.assert_allclose(withdraw(volume, weights, 3.), [.01, .5, .5, 0])
        self.assertFalse(withdraw(volume, weights*0, 2.).any())

    def test_distance_direction_and_occlusion(self):
        bed = np.zeros((41, 41))
        bed[:, 21] = 6
        tip = np.array([-2., 0., 2.])
        xyz = np.array([[-2., 0., 1.], [3., 0., .1], [-2., 0., 3.], [-2., 10., 0.]])
        for cls in (GridBlood, VirtualBlood):
            with self.subTest(cls=cls):
                f = cls(bed, 1., (20, 20), .4, 12.)
                np.testing.assert_allclose(f.weights(tip, xyz, 10.), [.9, 0, 0, 0])
                self.assertEqual(f.suction(tip, 10, 1), 0.)

    def test_concurrent_bleeding_and_suction(self):
        for cls in (GridBlood, VirtualBlood):
            with self.subTest(cls=cls):
                f = cls(np.zeros((51, 51)), 1., (25, 25), .8, 30.)
                tip = np.array([0., 0., 6.])
                for _ in range(50):
                    before = f.volume_ml
                    f.advance(.01)
                    removed = f.suction(tip, 20., .002)
                    self.assertAlmostEqual(removed, .002)
                    self.assertGreater(f.volume_ml, before)
                self.assertAlmostEqual(f.emitted_ml, .4)
                self.assertAlmostEqual(f.sucked_ml, .1)
                self.assertAlmostEqual(f.volume_ml, .3)
                self.assertAlmostEqual(f.snapshot()['volume_ml'].sum(), f.volume_ml)
                self.assertEqual(f.suction(np.array([0., 0., 40.]), 10., 2.), 0.)
                f.reset()
                self.assertEqual(f.sucked_ml, 0.)
                self.assertEqual(f.volume_ml, 0.)

    def test_virtual_motion_and_particle_deactivation(self):
        bed = np.tile(np.linspace(10, 0, 61), (61, 1))
        f = VirtualBlood(bed, 1., (30, 30), .5, 30.)
        f.advance(.01)
        f.bleeding = False
        initial = f.xyz[f.active, 0].mean()
        for _ in range(25):
            f.advance(.01)
        self.assertGreater(f.xyz[f.active, 0].mean(), initial+1.)
        self.assertAlmostEqual(f.volumes.sum(), f.depth.sum()*f.cell_ml)
        tip = np.array([0., 0., 10.])
        self.assertAlmostEqual(f.suction(tip, 20, .001), .001)
        self.assertTrue((f.volumes >= 0).all())
        self.assertAlmostEqual(f.suction(tip, 20, 1), .004)
        self.assertFalse(f.active.any())
        self.assertFalse(f.depth.any())
        self.assertEqual(f.suction(tip, 20, 1), 0.)

    def test_virtual_slots_grow_and_reuse(self):
        f = VirtualBlood(np.zeros((41, 41)), 1., (20, 20), 6., 100.)
        f.emit(1.)
        self.assertGreater(f.active.sum(), 4096)
        self.assertAlmostEqual(f.volume_ml, 6.)
        capacity = f.volumes.size
        f.suction(np.array([0, 0, 2]), 10, 10)
        f.emit(.1)
        self.assertAlmostEqual(f.volume_ml, .6)
        self.assertEqual(capacity, f.volumes.size)


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)/'scene.xml'
        coords = ' '.join(map(str, itertools.chain.from_iterable(
            itertools.product((-.05, .05), (-.05, .05), (-.02, .02)))))
        cls.path.write_text(f'''<mujoco>
            <asset><mesh name="box" vertex="{coords}"/></asset>
            <worldbody><body name="tissuelab">
            <geom type="mesh" mesh="box" name="organ" contype="0" conaffinity="0"/>
            </body></worldbody></mujoco>''')

    def test_actions_rewards_and_reset(self):
        for cls in (GridScene, VirtualScene):
            with self.subTest(cls=cls):
                s = cls(self.path, source=(0, 0), manual=True, rate=.8, flow=.2, radius=16)
                self.assertEqual(s.model.nv, 0)
                self.assertEqual(s.model.nmocap, 1)
                s.command(0, 0, pump=False)
                s.step(.1)
                self.assertEqual(s.metrics['suction_step_ml'], 0.)
                before = s.film.volume_ml
                s.command(0, 0, pump=True)
                s.step(.05)
                self.assertGreater(s.film.volume_ml, before)
                self.assertGreater(s.metrics['reward'], 0.)
                self.assertAlmostEqual(s.metrics['suction_step_ml'], .01)
                self.assertAlmostEqual(s.metrics['balance_error_ml'], 0.)
                s.update_mesh()
                self.assertTrue(s.model.mesh_face[s.fi].any())
                self.assertGreater(np.ptp(s.texture[:, 0]), 0)
                s.command(0, 0, z=s.film.source_z-1)
                s.step(.05)
                self.assertEqual(s.metrics['contact'], 1)
                self.assertEqual(s.metrics['suction_step_ml'], 0.)
                self.assertLess(s.metrics['reward'], 0.)
                np.testing.assert_allclose(s.data.site('suction_tip').xpos, (s.tip+s.origin)*.001)
                s.reset()
                self.assertEqual(s.metrics['reward'], 0.)
                self.assertEqual(s.metrics['remaining_ml'], 0.)
                self.assertFalse(s.model.mesh_face[s.fi].any())

    def test_fixed_tip_and_csv(self):
        s = GridScene(self.path, source=(0, 0), tip=(0, 0), start=.1, stop=.25)
        path = self.path.with_suffix('.csv')
        capture = Capture(s, csv_path=path)
        try:
            capture.save(s)
            for _ in range(10):
                s.step(.05)
                capture.save(s)
        finally:
            capture.close()
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 11)
        self.assertAlmostEqual(float(rows[2]['suction_ml']), 0.)
        self.assertGreater(float(rows[-1]['suction_ml']), 0.)
        self.assertAlmostEqual(float(rows[-1]['emitted_ml']), .25*.85)
        self.assertAlmostEqual(sum(float(row['reward']) for row in rows), s.total_reward)
        self.assertAlmostEqual(sum(float(row['suction_step_ml']) for row in rows), s.film.sucked_ml)


if __name__ == '__main__':
    unittest.main()
