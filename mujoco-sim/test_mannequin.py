"""Headless geometry checks. Run with python mujoco-sim/test_mannequin.py."""
import itertools
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from simulate import load_table


class InsertTests(unittest.TestCase):
    def test_empty_opening(self):
        model = load_table()
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        self.assertEqual(model.ncam, 1)
        self.assertEqual(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, 'abdominal_lining'), -1)
        # Rays in the centre and near every corner must reach the recessed floor.
        for x, y in [(0., 0.), *itertools.product((-.08, .08), repeat=2), (.09, 0.)]:
            hit = np.zeros(1, dtype=np.int32)
            mj.mj_ray(model, data, np.array([x, y, 1.5]), np.array([0., 0., -1.]),
                      None, True, -1, hit)
            self.assertEqual(model.geom(hit[0]).name, 'torso' if x == .09 else 'insert_floor')

    def test_lining_follows_texture_and_covers_all_sides(self):
        # A flat-colour texture independent of the built-in fallback colour.
        coords = ' '.join(map(str, itertools.chain.from_iterable(itertools.product(
            (-.07, .07), (-.044, .044), (-.024, .024)))))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'scene.xml'
            path.write_text(f"""<mujoco><asset>
                <texture name="tex" type="2d" builtin="flat" rgb1=".83 .44 .25"
                         width="8" height="8"/>
                <material name="mat" texture="tex"/>
                <mesh name="sample" vertex="{coords}" texcoord="{'.5 .5 '*8}"/>
                </asset><worldbody><body name="tissuelab">
                <geom type="mesh" mesh="sample" name="sample" material="mat"/>
                </body></worldbody></mujoco>""")
            model = load_table(path)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        np.testing.assert_allclose(model.geom('insert_floor').rgba[:3], [.83, .44, .25], atol=.01)
        lining = model.geom('abdominal_lining')
        self.assertEqual(lining.contype[0], 0)
        self.assertEqual(lining.conaffinity[0], 0)
        tex_id = model.mat_texid[lining.matid[0], mj.mjtTextureRole.mjTEXROLE_RGB]
        self.assertGreaterEqual(tex_id, 0)
        hit = np.zeros(1, dtype=np.int32)
        for x, y in itertools.product(np.linspace(-.071, .071, 31), repeat=2):
            mj.mj_ray(model, data, np.array([x, y, 1.5]), np.array([0., 0., -1.]),
                      None, True, -1, hit)
            name = model.geom(hit[0]).name
            self.assertIn(name, ('sample', 'abdominal_lining'))
            if max(abs(x), abs(y)) > .070:
                self.assertEqual(name, 'abdominal_lining')
            if max(abs(x), abs(y)) < .03:
                self.assertEqual(name, 'sample')

    def test_insert_fit(self):
        # Off-centre test meshes include a wide insert and a deep insert.
        for size, scale in [((.08, .12, .05), 1), ((.408, .16, .08), .5),
                            ((.13, .11, .324), .5)]:
            with self.subTest(size=size), tempfile.TemporaryDirectory() as temp:
                coords = ' '.join(map(str, itertools.chain.from_iterable(
                    itertools.product(*[(0, length) for length in size]))))
                path = Path(temp)/'scene.xml'
                path.write_text(f'''<mujoco>
                    <asset><mesh name="sample" vertex="{coords}"/></asset>
                    <worldbody><body name="tissuelab" pos=".01 .02 .03">
                    <geom type="mesh" mesh="sample" name="sample" pos=".03 .01 .02"/>
                    </body></worldbody></mujoco>''')
                model = load_table(path)
                data = mj.MjData(model)
                mj.mj_forward(model, data)
                mesh = model.geom('sample').dataid[0]
                start = model.mesh_vertadr[mesh]
                local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
                geom = data.geom('sample')
                world = local @ geom.xmat.reshape(3, 3).T + geom.xpos
                lo, hi = world.min(axis=0), world.max(axis=0)
                np.testing.assert_allclose(hi-lo, np.array(size)*scale, atol=1e-6)
                np.testing.assert_allclose(lo[:2]+hi[:2], 0., atol=1e-6)
                self.assertAlmostEqual(lo[2], data.site('abdomen_floor').xpos[2], places=6)
                self.assertAlmostEqual(hi[2], .948, places=6)
                side = 2*model.geom('insert_floor').size[0]
                self.assertAlmostEqual(side, max(size[:2])*scale + .004, places=6)


if __name__ == '__main__':
    unittest.main()
