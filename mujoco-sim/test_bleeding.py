"""Regression checks for both demos using a small, synthetic sloped insert."""
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bleeding import BloodScene
from bleeding_particles import ParticleScene, DENSITY
from blood_flow import SurfaceFilm


class FilmTests(unittest.TestCase):
    def test_downhill_and_stop(self):
        bed = np.tile(np.maximum(0, 30-np.arange(41)), (41, 1))
        film = SurfaceFilm(bed, 1, (20, 9), .02, 50)
        film.advance(.25)
        initial = film.depth.copy()
        film.bleeding = False
        film.advance(1.)
        self.assertAlmostEqual(film.volume_ml, .005)
        self.assertGreater((initial*bed).sum(), (film.depth*bed).sum())
        self.assertGreater(film.depth[:, 30:].sum(), .95*film.depth.sum())
        self.assertGreaterEqual(film.depth.min(), 0.)

    def test_basin_and_reset(self):
        bed = np.full((31, 31), 8.)
        bed[9:22, 9:22] = 0
        film = SurfaceFilm(bed, 1., (15, 15), .04, 8.)
        film.advance(2)
        self.assertAlmostEqual(film.volume_ml, .08)
        self.assertFalse(film.depth[bed > 0].any())
        self.assertEqual(film.overflow_ml, 0.)
        film.reset()
        self.assertEqual(film.volume_ml, 0.)
        self.assertFalse(film.trace.any())

    def test_overflow_and_frame_rate(self):
        film = SurfaceFilm(np.zeros((13, 13)), 1., (6, 6), .5, .1)
        film.advance(1.5)
        self.assertGreater(film.overflow_ml, 0.)
        self.assertAlmostEqual(film.emitted_ml, film.volume_ml+film.overflow_ml)
        depth = film.depth.copy()
        film.reset()
        for _ in range(45):
            film.advance(1/30)
        np.testing.assert_allclose(film.depth, depth, atol=1e-12)


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name)/'scene.xml'
        vertices = []
        for x, y in itertools.product((-.05, .05), repeat=2):
            vertices.extend([x, y, -.02, x, y, .01+.2*y])
        coords = ' '.join(map(str, vertices))
        cls.path.write_text(f'''<mujoco>
            <asset><mesh name="wedge" vertex="{coords}"/></asset>
            <worldbody><body name="tissuelab">
            <geom type="mesh" mesh="wedge" name="wedge" contype="0" conaffinity="0"/>
            </body></worldbody></mujoco>''')

    def test_film_mesh(self):
        s = BloodScene(self.path, source=(0, 10))
        self.assertFalse(s.model.mesh_face[s.fi].any())
        s.step(.3)
        s.update_mesh()
        self.assertTrue(s.model.mesh_face[s.fi].any())
        self.assertAlmostEqual(s.film.emitted_ml, s.rate*.3)
        self.assertEqual(s.model.geom('blood_film').contype[0], 0)
        s.reset()
        self.assertFalse(s.model.mesh_face[s.fi].any())

    def test_particle_emission_contacts_and_reset(self):
        s = ParticleScene(self.path, source=(0, 10), count=32)
        self.assertAlmostEqual(s.model.body('drop_0').mass[0], DENSITY*s.drop_ml*1e-6, places=10)
        # A surface higher at +Y catches vertically flipped collision maps.
        field = s.model.hfield('contact_bed').data
        self.assertGreater(field[-5, 30], field[5, 30])
        s.step(.25)
        self.assertEqual(s.active, int(.25*s.rate/s.drop_ml))
        self.assertGreater(s.data.ncon, 0)
        self.assertLess(s.qpos[:s.active, 1].mean(), .01)
        self.assertTrue((s.groups[:s.active] == 0).all())
        self.assertTrue((s.groups[s.active:] == 5).all())
        previous = s.qpos.copy()
        released = s.active
        s.bleeding = False
        s.step(.1)
        self.assertEqual(s.active, released)
        self.assertFalse(np.array_equal(previous, s.qpos))
        s.reset()
        self.assertEqual(s.active, 0)
        self.assertTrue((s.groups == 5).all())
        for _ in range(5):
            s.step(.05)
        np.testing.assert_allclose(s.qpos, previous, atol=1e-9)
        s.step(.35)
        self.assertEqual(s.active, s.count)
        self.assertTrue((s.qpos[:, 2] >= s.floor).all())
        self.assertFalse(s.data.warning.number.any())

    def test_source_outside_opening(self):
        with self.assertRaisesRegex(ValueError, '出血点'):
            BloodScene(self.path, source=(100, 10))

    def test_high_frequency_births_stay_near_surface(self):
        s = ParticleScene(self.path, source=(0, 0), count=240, radius=.5)
        s.step(.14)
        self.assertEqual(s.active, int(.14*s.rate/s.drop_ml))
        self.assertLess(s.qpos[:s.active, 2].max(), s.rim/1000+.005)
        self.assertFalse(s.data.warning.number.any())


if __name__ == '__main__':
    unittest.main()
