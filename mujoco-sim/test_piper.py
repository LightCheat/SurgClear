"""Integration checks for the fixed station and the optional tool-carrying PiPERs."""
import itertools
import tempfile
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np

from piper import BASES, SIDES
from scenario_generator.generator import Options
from scenario_generator.scene import ScenarioScene
from simulate import load_table
from smoke_simulator.scene import SmokeScene


class StationTests(unittest.TestCase):
    def test_native_simulation(self):
        model = load_table(piper=True)
        self.assertEqual((model.nq,model.nu,model.nmocap), (16,14,0))
        d = mj.MjData(model)
        mj.mj_resetDataKeyframe(model,d,model.key('piper_home').id)
        mj.mj_step(model,d,nstep=250)
        for name,base in zip(SIDES,BASES):
            self.assertEqual(model.body(name+'_post').jntnum,0)
            np.testing.assert_allclose(d.body(name+'_base_link').xpos,base)
            self.assertEqual(d.geom(name+'_foot').xpos[2],model.geom(name+'_foot').size[2])
            for i in range(1,7):
                joint=model.joint(f'{name}_joint{i}')
                self.assertEqual(joint.type, mj.mjtJoint.mjJNT_HINGE)
                self.assertTrue(joint.limited)
                self.assertLess(joint.range[0],d.joint(joint.name).qpos[0])
                self.assertGreater(joint.range[1],d.joint(joint.name).qpos[0])
        self.assertEqual(d.ncon,0)
        np.testing.assert_allclose(d.qpos,model.key('piper_home').qpos,atol=1e-5)


class InstrumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path=Path(tmp.name)/'scene.xml'
        vertices=' '.join(str(x) for p in itertools.product((-.055,.055),(-.055,.055),(-.02,.02)) for x in p)
        cls.path.write_text(f'''<mujoco><asset><mesh name="organ" vertex="{vertices}"/></asset>
            <worldbody><body name="tissuelab"><geom name="organ" type="mesh" mesh="organ"
            contype="0" conaffinity="0"/></body></worldbody></mujoco>''')
        cls.scene=SmokeScene(cls.path,seed=40,piper=True)

    def check_state(self,s):
        self.assertEqual(s.model.nmocap,0)
        self.assertEqual(s.data.ncon,0)
        for name,body,site,target in [('left','cautery','electrode',s.torch),
                                      ('right','suction_tool','suction_tip',s.tip)]:
            self.assertEqual(s.model.body(body).parentid,s.model.body(name+'_link6').id)
            np.testing.assert_allclose(s.data.site(site).xpos*1000,s.origin+target,atol=.001,rtol=0)
            np.testing.assert_allclose(s.data.body(body).xmat.reshape(3,3),np.eye(3),atol=1e-5)
        self.assertTrue((s.data.qpos>=s.model.jnt_range[:,0]).all())
        self.assertTrue((s.data.qpos<=s.model.jnt_range[:,1]).all())

    def test_bimanual_rollout_and_reset(self):
        s=self.scene
        s.reset(seed=40)
        start=s.data.qpos.copy()
        for _ in range(100):
            s.step(.05)
            self.check_state(s)
        for i in (0,8):
            self.assertGreater(np.linalg.norm(start[i:i+6]-s.data.qpos[i:i+6]),.001)
        self.assertGreater(s.smoke.removed,0)
        s.reset(seed=40)
        np.testing.assert_allclose(s.data.qpos,start,atol=1e-8)

    def test_unreachable_commands_keep_last_tool_pose(self):
        s=self.scene
        s.reset(seed=40)
        start=s.data.qpos.copy()
        with self.assertRaises(ValueError):
            s.command(0,0,3000,pump=True)
        with self.assertRaises(ValueError):
            s.command_cautery(0,0,lift=3000)
        self.assertTrue(s.auto)
        self.assertFalse(s.pump)
        np.testing.assert_allclose(start,s.data.qpos)
        self.check_state(s)
        s.command(6,3,980,pump=True)
        s.command_cautery(-5,2)
        self.check_state(s)

    def test_same_tissue_and_events_with_arms(self):
        ref=ScenarioScene(self.path,options=Options(difficulty='hard',auto=True,seconds=4),seed=40)
        s=ScenarioScene(self.path,config=ref.config,piper=True)
        self.assertEqual(s.surface.version,ref.surface.version)
        for _ in range(80):
            s.step(.05)
            self.check_state(s)
        self.assertGreater(s.film.emitted_ml,0)
        self.assertGreater(s.smoke.generated,0)
        self.assertLess(s.metrics['right_error_mm'],.001)
        self.assertLess(s.metrics['left_error_mm'],.001)
