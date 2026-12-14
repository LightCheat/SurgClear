"""Smoke state and integration checks. Set SMOKE_GL_TEST=1 for the EGL occlusion test."""
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from smoke_simulator.particles import Emitter, Smoke
from smoke_simulator.scene import SmokeScene
from suction_state import Terrain


class SmokeTests(unittest.TestCase):
    def test_growth_visibility_suction_and_lifetime(self):
        origin = np.zeros(3)
        tip = np.array([0., 0., 33.])
        for pump in (False, True):
            with self.subTest(pump=pump):
                s = Smoke(40, wind=(0, 0))
                e = Emitter(origin)
                s.step(.01, [e], tip, False)
                size, opacity = s.size[0], s.optical_depth[0]
                for _ in range(65):
                    s.step(.01, [e], tip, False)
                self.assertGreater(s.size[0], size)
                self.assertLess(s.optical_depth[0], opacity)
                self.assertGreater(s.xyz[:, 2].mean(), 3.)
                self.assertLess(s.visibility(origin), 1.)
                self.assertEqual(s.visibility(tip+[0, 0, 50]), 1.)
                removed = 0.
                for _ in range(200):
                    removed += s.step(.01, [e], tip, pump)
                    self.assertEqual(s.generated, s.mass+s.removed+s.expired)
                self.assertEqual(s.removed, removed)
                self.assertEqual(removed > 0., pump)
                for _ in range(600):
                    s.step(.01, [], tip, False)
                self.assertEqual(s.mass, 0.)
                self.assertEqual(s.expired, s.generated-removed)
                self.assertEqual(s.visibility(origin), 1.)

    def test_cone_and_terrain_occlusion(self):
        s = Smoke(40)
        s.xyz = np.array([[0.,0.,0.], [0.,0.,21.], [10.,0.,0.],
                          [0.,0.,-60.], [0.,0.,20.], [17.,0.,19.]])
        tip = np.array([0.,0.,20.])
        pull, mask = s.suction_field(tip, (0,0,-1))
        np.testing.assert_array_equal(mask, [1,0,1,0,1,0])
        self.assertTrue(pull[2,0] < 0 < pull[2,2])
        _, mask = s.suction_field(tip, (1,0,0))
        np.testing.assert_array_equal(mask, [0,0,0,0,1,1])
        terrain = Terrain(np.zeros((41,41)), 1., (20,20))
        terrain.bed[:, 25] = 15.
        _, mask = s.suction_field(tip, (0,0,-1), terrain)
        self.assertFalse(mask[2])
        with self.assertRaises(ValueError):
            s.suction_field(tip, (0,0,0))

    def test_capture_at_mouth_and_multiple_emitters(self):
        s = Smoke(4)
        tip = np.array([0., 0., 40.])
        sources = [Emitter(tip), Emitter(np.zeros(3), 'steam')]
        removed = s.step(.01, sources, tip, True)
        self.assertGreater(removed, 0.)
        self.assertGreater(s.mass, 0.)
        self.assertTrue((s.xyz[:, 2] < 1).all())
        self.assertEqual(s.mass+removed, s.generated)

    @unittest.skipUnless(os.environ.get('SMOKE_GL_TEST') == '1', 'requires OpenGL 3.3 with EGL')
    def test_depth_occludes_smoke_per_pixel(self):
        # Start a fresh process to choose EGL before the first MuJoCo import.
        subprocess.run([sys.executable, '-E', '-B', '-c', """
from smoke_simulator.renderer import configure_gl, Billboards
configure_gl(True)
import mujoco as mj
import numpy as np
ctx = mj.GLContext(96, 64)
ctx.make_current()
b = Billboards(96, 64)
d = np.full((64, 96), .25, np.float32)
d[:, :48] = .1
sprites = np.array([[48, 32, .18, 25, 1., 0., .35, .2]])
t = b.draw(sprites, d)
assert t[:, :48].max() == 0. and t[:, 48:].max() > .05
np.testing.assert_allclose(b.draw(np.repeat(sprites, 2, axis=0), d), 2*t)
b.close()
ctx.free()
"""], check=True, cwd=Path(__file__).parent)


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)/'scene.xml'
        points = product((-.05,.05), (-.05,.05), (-.02,.02))
        vertices = ' '.join(str(x) for point in points for x in point)
        cls.path.write_text(f'''<mujoco>
            <asset><mesh name="organ" vertex="{vertices}"/></asset>
            <worldbody><body name="tissuelab">
            <geom type="mesh" mesh="organ" name="organ" contype="0" conaffinity="0"/>
            </body></worldbody></mujoco>''')

    def test_overview_tracks_actual_sites_once_per_step(self):
        from smoke_simulator.overview import Overview
        s = SmokeScene(self.path, seed=40, source=(0, 0), start=.45)
        display = Overview(20)
        display.update(s)
        start = s.tip.copy()
        s.step(.4)
        np.testing.assert_array_equal(start, s.tip)
        self.assertAlmostEqual(s.torch[2], s.anchor[2])
        s.step(.25)
        self.assertGreater(np.linalg.norm(s.tip-start), 0.)
        display.update(s)
        display.update(s)
        self.assertEqual(len(display.trail), 2)
        sites = np.stack([s.data.site(name).xpos for name in ('electrode', 'suction_tip')])
        np.testing.assert_allclose(display.trail[-1][1], sites*1000-s.origin-s.anchor, atol=1e-8)
        s.reset()
        display.update(s)
        self.assertEqual(len(display.trail), 1)

    @unittest.skipUnless(os.environ.get('SMOKE_GL_TEST') == '1', 'requires OpenGL 3.3 with EGL')
    def test_global_preview_keeps_recordings_free_of_annotations(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            subprocess.run([sys.executable, '-E', '-B', 'smoke_demo.py', '--global', '--seed', '40',
                            '--tissue', str(self.path), '--preview', str(path/'test.png'),
                            '--seconds', '.05', '--record', tmp], check=True, cwd=Path(__file__).parent)
            with Image.open(path/'test.png') as preview:
                self.assertEqual(preview.size, (1440, 704))
                left = np.asarray(preview)[:600, :960]
            with np.load(next(path.glob('Smoke_*/000001.npz'))) as sample:
                self.assertEqual(sample['rgb'].shape, left.shape)
                self.assertEqual(sample['depth_m'].shape, left.shape[:2])
                changed = np.any(sample['rgb'] != left, axis=2)
                self.assertGreater(changed.sum(), 1000)
                self.assertLess(changed.mean(), .05)

    def test_contact_and_reward(self):
        s = SmokeScene(self.path, source=(0,0), manual=True, seed=40)
        with self.assertRaises(ValueError):
            s.command_cautery(1000., 0.)
        for lift, powered in [(12., True), (0., False)]:
            s.command_cautery(2., 0., lift=lift, powered=powered)
            s.step(.2)
            self.assertEqual(s.smoke.generated, 0.)
        s.command_cautery(2., 0.)
        s.step(.8)
        self.assertGreater(s.smoke.generated, 0.)
        self.assertEqual(s.film.emitted_ml, 0.)
        s.command(2., 0., z=s.contact[2]+24., pump=True)
        s.step(.8)
        m = s.metrics
        self.assertGreater(m['smoke_removed_step_u'], 0.)
        self.assertEqual(m['smoke_balance_error_u'], 0.)
        self.assertAlmostEqual(m['reward'], m['smoke_removed_step_u']+.6*m['visibility_delta'])
        self.assertAlmostEqual(s.total_reward, s.smoke.removed+.6*(s.visibility-1.))

    def test_steam_requires_blood(self):
        s = SmokeScene(self.path, source=(0,0), manual=True, seed=40, kind='steam')
        s.bleeding = False
        s.step(.5)
        self.assertEqual(s.smoke.generated, 0.)
        s.bleeding = True
        s.step(1.5)
        self.assertGreater(s.smoke.generated, 0.)
        self.assertGreater(s.film.volume_ml, 0.)
        self.assertAlmostEqual(s.metrics['balance_error_ml'], 0.)
        self.assertEqual(s.smoke.removed, 0.)

    def test_random_reset_and_seeded_replay(self):
        s = SmokeScene(self.path, seed=40, kind='coag')
        s.step(1.)
        anchor, original = s.anchor.copy(), s.smoke.snapshot()
        self.assertGreater(s.smoke.mass, 0.)
        s.reset()
        self.assertFalse(np.array_equal(s.anchor, anchor))
        np.testing.assert_allclose(s._surface(s.anchor[:2]), s.anchor)
        self.assertEqual(s.smoke.mass, 0.)
        self.assertEqual(s.metrics['total_reward'], 0.)
        self.assertEqual(s.visibility, 1.)
        s.reset(seed=40)
        np.testing.assert_array_equal(s.anchor, anchor)
        s.step(1.)
        for key, value in s.smoke.snapshot().items():
            np.testing.assert_array_equal(value, original[key])


if __name__ == '__main__':
    unittest.main()
