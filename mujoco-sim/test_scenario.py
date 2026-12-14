"""Scenario integration tests on a self-contained, two-part insert."""

import json
import tempfile
import unittest
from copy import deepcopy
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from scenario_generator.generator import Options, events, generate, validate
from scenario_generator.scenario_manager import Dataset, load_config
from scenario_generator.scene import ScenarioScene


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / 'scene.xml'
        vertices = ' '.join(
            str(x) for p in product((-0.024, 0.024), (-0.05, 0.05), (-0.02, 0.02)) for x in p
        )
        cls.path.write_text(f'''<mujoco>
            <asset><mesh name="part" vertex="{vertices}"/></asset>
            <worldbody><body name="tissuelab">
            <geom type="mesh" mesh="part" name="left" pos="-.025 0 0" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="part" name="right" pos=".025 0 -.01" contype="0" conaffinity="0"/>
            </body></worldbody></mujoco>''')
        cls.scene = ScenarioScene(cls.path, seed=0)

    def make(self, seed=40, **kw):
        return generate(self.scene.surface, self.path, seed, Options(**kw))

    def test_surface_registry_and_first_hit(self):
        surface = self.scene.surface
        self.assertEqual(set(surface.registry), {'left', 'right'})
        cfg = self.make(blood_organ='left', smoke_organ='right', difficulty='hard')
        for event in events(cfg):
            self.assertEqual(event['organ'], 'left' if 'rate' in event else 'right')
            point = np.asarray(event['position'])
            geom, top = surface.ray(point + [0, 0, 0.2], [0, 0, -1])
            self.assertEqual(geom, event['geom_id'])
            np.testing.assert_allclose(top, point)
            picked = surface.pick(point + [0, 0, 0.2], [0, 0, -1])
            np.testing.assert_allclose(picked['position'], point)
            np.testing.assert_allclose(event['normal'], [0, 0, 1], atol=1e-6)
        with self.assertRaises(ValueError):
            self.make(blood_organ='not_a_mesh')

    def test_seed_and_curriculum(self):
        a = self.make(20261214001)
        self.assertEqual(a, self.make(20261214001))
        b = self.make(20261214001, split='testing')
        self.assertNotEqual(a['scenario']['physics_seed'], b['scenario']['physics_seed'])
        self.assertNotEqual(events(a)[0]['position'], events(b)[0]['position'])
        for level in range(1, 5):
            cfg = self.make(level=level)
            if level <= 2:
                self.assertEqual(len(events(cfg)), level)
            else:
                self.assertEqual(cfg['scenario']['type'], 'mixed')
                self.assertGreaterEqual(len(events(cfg)), 4)
            if level == 3:
                ordered = sorted(events(cfg), key=lambda e: e['start_time'])
                self.assertEqual(['rate' in e for e in ordered], [True, False, True, False])

    def test_tight_schedule_reserves_travel(self):
        for seed in (0, 5, 68, 101):
            cfg = self.make(seed, seconds=4.0, blood_count=3, smoke_count=3)
            self.assertEqual(len({e['start_time'] for e in events(cfg)}), 6)
            smoke = cfg['smoke']['events']
            for a, b in pairwise(smoke):
                self.assertGreaterEqual(b['start_time'] - a['start_time'] - a['duration'], 0.12 - 1e-9)

    def test_reject_floating_tampered_and_overlapping_sources(self):
        cfg = self.make(smoke_count=2)
        for key, value in [
            ('position', [0.0, 0.0, 1.8]),
            ('normal', [0.0, 0.0, 0.0]),
            ('rate', -1),
            ('face', 999),
            ('mesh', 'bad'),
            ('barycentric', [1.0, 1.0, 1.0]),
        ]:
            bad = deepcopy(cfg)
            bad['blood']['sources'][0][key] = value
            with self.assertRaises(ValueError):
                validate(bad, self.scene.surface)
        bad = deepcopy(cfg)
        bad['environment']['geometry_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            self.scene.reset(config=bad)
        a, b = cfg['smoke']['events']
        b['start_time'] = a['start_time'] + 0.1
        with self.assertRaises(ValueError):
            self.scene.reset(config=cfg)

    def test_multi_inlet_volume_and_live_contacts(self):
        s = self.scene
        cfg = self.make(blood_count=2, smoke_count=2, seconds=5.0, blood_rate=0.12)
        for i, e in enumerate(cfg['blood']['sources']):
            e.update(initial_blood_volume=0.005, start_time=0.5 + i * 0.25, duration=2.0, ramp=1.0)
        for i, e in enumerate(cfg['smoke']['events']):
            e.update(start_time=1.0 + i * 2.0, duration=0.75, mode='cut')
        s.reset(config=cfg)
        self.assertAlmostEqual(s.film.volume_ml, 0.01)
        s.step(0.5)
        self.assertAlmostEqual(s.film.volume_ml, 0.01)
        for i in range(2):
            s.step(0.6 if not i else 1.0)
            self.assertTrue(s.emitters[0].enabled)
            np.testing.assert_allclose(
                s.data.site('electrode').xpos, cfg['smoke']['events'][i]['position']
            )
            before = s.smoke.generated
            s.step(1.0)
            self.assertFalse(s.emitters[0].enabled)
            self.assertGreater(s.smoke.generated, before)
        s.step(1.0)
        self.assertAlmostEqual(s.film.emitted_ml, 2 * (0.005 + 0.12 * 1.5))
        self.assertAlmostEqual(s.metrics['balance_error_ml'], 0.0)
        self.assertEqual(s.metrics['smoke_balance_error_u'], 0.0)
        self.assertEqual(sum(s.episodes.smoke_u.values()), s.smoke.generated)
        self.assertAlmostEqual(s.data.time, 5.0)
        self.assertTrue(s.result()['complete'])

    def test_reset_and_isolation(self):
        s = self.scene
        for kind in ('mixed', 'clean', 'blood', 'smoke'):
            cfg = s.reset(seed=71, options=Options(kind=kind, seconds=4.0))
            self.assertEqual(s.smoke.generated, 0.0)
            self.assertEqual(s.film.time, 0.0)
            s.step(4.0)
            self.assertEqual(s.film.emitted_ml > 0.0, kind in ('blood', 'mixed'))
            self.assertEqual(s.smoke.generated > 0.0, kind in ('smoke', 'mixed'))
            before = s.result()
            s.reset(config=cfg)
            s.step(4.0)
            self.assertEqual(s.result(), before)

    def test_yaml_and_run_history(self):
        s = self.scene
        s.reset(seed=9, options=Options(kind='mixed', difficulty='easy', seconds=4.0))
        with tempfile.TemporaryDirectory() as root:
            db = Dataset(root)
            folder = db.register(s)
            stored = load_config(folder)
            self.assertEqual(stored, s.config)
            for _ in range(2):
                s.reset(config=stored)
                db.begin(s)
                s.step(0.05)
                db.log.save(s)
                db.finish(s)
            self.assertEqual(len(list(folder.glob('runs/*/steps.csv'))), 2)
            self.assertFalse(json.loads((folder / 'result.json').read_text())['complete'])
            stored['blood']['sources'][0]['rate'] += 0.03
            s.reset(config=stored)
            self.assertNotEqual(db.register(s), folder)
            self.assertEqual(len(db.history()), 2)


if __name__ == '__main__':
    unittest.main()
