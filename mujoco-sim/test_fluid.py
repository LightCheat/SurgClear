"""CPU solver and randomized reset tests with a synthetic sloped insert."""
import itertools
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np

from bleed_episode import BleedEpisodes
from fluid_blood import PBFBlood, SPHBlood
from suction_grid import GridScene
from suction_particles import VirtualScene
from suction_pbf import PBFScene
from suction_sph import SPHScene


class EpisodeTests(unittest.TestCase):
    def test_cliffs_and_non_tissue_excluded(self):
        bed = np.zeros((51, 51))
        bed[:, 25:] = 30
        hits = np.full(bed.shape, -1)
        hits[5:45, 5:45] = 8
        hits[5:18, 5:45] = 9
        e = BleedEpisodes(seed=40)
        e.bind(bed, hits, 1.)
        for _ in range(100):
            e.draw()
            self.assertEqual(hits[e.pos], e.geom_id)
            self.assertNotEqual(e.geom_id, -1)
            self.assertTrue((hits[e.patch] == e.geom_id).all())
            self.assertEqual(np.ptp(bed[e.patch]), 0.)
            self.assertEqual(tuple(a[0] for a in e.patch), e.pos)
        with self.assertRaises(ValueError):
            e.bind(bed, hits*0-1, 1.)

    def test_smooth_onset_independent_of_step_size(self):
        for dt in (.002, .01, .05):
            e = BleedEpisodes(seed=6, rate=.2, volume=.41, ramp=1.6)
            e.bind(np.zeros((11, 11)), np.ones((11, 11), int), 1.)
            e.draw()
            emitted = 0.
            for _ in range(round(.5/dt)):
                emitted += dt*e.step_rate(dt, True, emitted)
            self.assertAlmostEqual(emitted, .2*1.6*(.3125**3-.5*.3125**4))
            self.assertLess(emitted, .01)
            self.assertEqual(e.step_rate(dt, False, emitted), 0.)
            self.assertLess(e.step_rate(dt, True, emitted), .001)
            for _ in range(round(4/dt)):
                emitted += dt*e.step_rate(dt, True, emitted)
            self.assertAlmostEqual(emitted, .41)


class FluidTests(unittest.TestCase):
    def test_compressed_cloud_relaxes_in_both_solvers(self):
        initial = np.array(list(itertools.product((-.24, .24), (-.24, .24), (.24, .72))))
        results = []
        for cls in (PBFBlood, SPHBlood):
            f = cls(np.zeros((41, 41)), 1., (20, 20), .18, 30.)
            f.bleeding = False
            f.xyz[:8] = initial
            f.volumes[:8] = .0018
            f.advance(.002)
            self.assertGreater(np.ptp(f.xyz[:8, 0]), np.ptp(initial[:, 0]))
            self.assertTrue(np.isfinite(f.velocity).all())
            self.assertGreater(f.density[:8].min(), 0.)
            self.assertLess(f.density[:8].max(), 1.05)
            self.assertAlmostEqual(f.volume_ml, 8*.0018)
            results.append(f.xyz[:8].copy())
        self.assertFalse(np.allclose(*results))

    def test_downhill_and_suction_conserve_volume(self):
        bed = np.tile(np.linspace(30, 0, 81), (81, 1))
        for cls in (PBFBlood, SPHBlood):
            with self.subTest(cls=cls):
                f = cls(bed, 1., (40, 40), .15, 35.)
                for _ in range(40):
                    f.advance(.01)
                active = f.xyz[f.active]
                self.assertGreater(active[:, 0].mean(), 1.)
                self.assertGreaterEqual((active[:, 2]-f.sample(f.bed, active[:, :2])).min(), -1e-8)
                self.assertAlmostEqual(f.snapshot()['volume_ml'].sum(), f.volume_ml)
                self.assertAlmostEqual(f.suction(np.array([5., 0., 20.]), 40., .01), .01)
                self.assertAlmostEqual(f.emitted_ml, f.volume_ml+f.sucked_ml+f.overflow_ml)


class ResetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)/'scene.xml'
        vertices = []
        for x, y in itertools.product((-.05, .05), (-.04, .04)):
            vertices.extend([x, y, -.02, x, y, .01+.25*x])
        coordinates = ' '.join(map(str, vertices))
        cls.path.write_text(f'''<mujoco>
            <asset><mesh name="organ" vertex="{coordinates}"/></asset>
            <worldbody><body name="tissuelab">
            <geom type="mesh" mesh="organ" name="organ" contype="0" conaffinity="0"/>
            </body></worldbody></mujoco>''')

    def test_replay_and_actual_mesh_hits(self):
        episodes = []
        for cls in (PBFScene, SPHScene, GridScene, VirtualScene):
            s = cls(self.path, randomize=True, seed=14)
            episode = s.episodes
            episodes.append((episode.pos, episode.peak, episode.limit))
            for _ in range(2):
                for row, col in zip(*episode.patch):
                    xy = s.film.axis[[col, row]]
                    origin = np.r_[(xy+s.origin[:2])*.001, 1.25]
                    distance = mj.mj_rayMesh(s.model, s.data, episode.geom_id,
                                              origin, np.array([0., 0., -1.]))
                    self.assertGreater(distance, 0.)
                    self.assertAlmostEqual((1.25-distance)*1000, s.film.bed[row, col])
                if hasattr(s.film, 'emit_sites'):
                    s.film.emit(.01)
                    np.testing.assert_allclose(s.film.xyz[0], np.r_[s.film.source_xy,s.film.source_z])
                    s.reset(seed=14)
                s.step(.5)
                self.assertLess(s.film.emitted_ml, .01)
                if _ == 0:
                    first = s.film.snapshot()
                    s.command(*s.film.source_xy)
                    s.step(.05)
                    s.reset()
                    self.assertEqual(s.metrics['seed'], 15)
                    self.assertNotEqual((episode.pos, episode.peak, episode.limit), episodes[-1])
                    self.assertFalse(s.pump)
                    self.assertEqual(s.metrics['total_reward'], 0.)
                    self.assertEqual(s.film.sucked_ml, 0.)
                    self.assertEqual(s.film.volume_ml, 0.)
                    self.assertEqual(s.data.time, 0.)
                    s.reset(seed=14)
                else:
                    for name, value in s.film.snapshot().items():
                        np.testing.assert_array_equal(first[name], value)
        self.assertEqual(len(set(episodes)), 1)

    def test_fixed_overrides_and_budget(self):
        s = PBFScene(self.path, seed=4, source=(0, 0), rate=.12, volume=.04, manual=True)
        s.step(2.)
        self.assertAlmostEqual(s.film.emitted_ml, .04)
        self.assertFalse(s.bleeding)
        self.assertAlmostEqual(s.metrics['balance_error_ml'], 0.)
        s.reset()
        np.testing.assert_allclose(s.film.source_xy, 0., atol=1e-9)
        self.assertEqual(s.rate, .12)
        self.assertEqual(s.episodes.limit, .04)


if __name__ == '__main__':
    unittest.main()
