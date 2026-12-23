"""Two independent AgileX PiPER arms with bolted vertical extrusion pedestals."""
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
SIDES = ('left', 'right')
# Origin at floor level, X toward the feet, Y toward the far rail. Units are metres.
BASES = ((-.48, .38, .96), (.48, .38, .90))
HOME = ((-.092, 1.868, -1.280, .990, .726, -1.514),
        (-.040, 1.643, -1.188, -.891, .548, 1.163))
TOOL_NAMES = ('cautery', 'suction_tool')
SHAFTS = (np.array([-1., .24, .95]), np.array([1., .45, .85]))
ELBOW = .026
GAPS = (.0044, .0048)


def _stand(spec, name, position, color):
    """Fixed 80 mm profile. A structural core, fluted faces, end plates and anchors."""
    import mujoco as mj
    x,y,h = position
    post = spec.worldbody.add_body(name=name+'_post', pos=[x,y,0])
    steel, silver, groove = [.43,.48,.54], [.75,.80,.85], [.14,.18,.22]

    def part(pos, half, rgb, label='', bolt=False):
        post.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER if bolt else mj.mjtGeom.mjGEOM_BOX,
                      name=name+'_'+label if label else '', pos=pos, size=half, rgba=[*rgb,1.],
                      contype=int(bool(label)), conaffinity=int(bool(label)))

    part([0,0,.009], [.112,.102,.009], steel, 'foot')
    part([0,0,h-.008], [.072,.070,.008], steel, 'plate')
    part([0,0,h/2+.001], [.038,.038,h/2-.017], groove, 'extrusion')
    for side in (-1,1):
        for u,r in [(-.030,.008), (0.,.016), (.030,.008)]:
            part([u,.039*side,h/2], [r,.001,h/2-.018], silver)
            part([.039*side,u,h/2], [.001,r,h/2-.018], silver)
        for sy in (-1,1):
            part([side*.088,sy*.078,.020], [.013,.002,0], groove, bolt=True)
            part([side*.088,sy*.078,.026], [.008,.004,0], silver, bolt=True)
            part([side*.059,sy*.057,h+.003], [.005,.003,0], groove, bolt=True)
        part([side*.050,0,.048], [.010,.028,.030], steel)
        part([0,side*.050,.048], [.028,.010,.030], steel)
    part([0,0,h-.029], [.044,.044,.012], groove)
    part([0,0,h-.025], [.045,.045,.004], color)
    return post.add_frame(pos=[0,0,h],quat=Rotation.from_euler('z',-1. if x<0 else 1.-np.pi).as_quat(scalar_first=True))


def _mount(wrist, i):
    # Keep the original instrument axes in world space. The last link's local
    # +Z points down the instrument. The two jaws close along its lateral Y axis.
    shaft = SHAFTS[i]
    z = -shaft/np.linalg.norm(shaft)
    y = np.cross([0.,0.,1.],z)
    y /= np.linalg.norm(y)
    rotation = np.column_stack((np.cross(y,z), y, z))
    handle = shaft*(.174 if i == 0 else .165)
    if i == 1:
        handle[2] += ELBOW
    return wrist.add_body(name=TOOL_NAMES[i],pos=rotation.T@(-handle)+[0,0,.116],
                          quat=Rotation.from_matrix(rotation.T).as_quat(scalar_first=True),
                          gravcomp=1.)


def add_pair(spec, tools=False):
    """Attach namespaced Menagerie arms to a table spec. No network or ROS at runtime."""
    import mujoco as mj
    with zipfile.ZipFile(ASSETS/'piper-meshes.zip') as z:
        blobs = {p:z.read(p) for p in z.namelist()}
    xml = (ASSETS/'piper.xml').read_text()
    mounts = []
    home, ctrl = [], []
    for i, name in enumerate(SIDES):
        frame = _stand(spec,name,BASES[i],([1.,.48,.13],[.04,.78,.74])[i])
        arm = mj.MjSpec.from_string(xml,assets=blobs)
        arm.delete(arm.keys[0])
        for g in arm.geoms:
            if g.group == 3:
                g.rgba[3] = 0.  # preserve collision shapes without painting convex proxies
            if tools:
                g.group = 5  # exclude robots from the initial downward tissue ray cast
        spec.attach(arm,prefix=name+'_',frame=frame)
        wrist = spec.body(name+'_link6')
        wrist.add_site(name=name+'_grip',pos=[0.,0.,.116],size=[.001]*3,rgba=[0]*4)
        if tools:
            mounts.append(_mount(wrist,i))
        opening = GAPS[i] if tools else .016
        home.extend((*HOME[i], opening, -opening))
        ctrl.extend((*HOME[i],opening))
    spec.add_key(name='piper_home',qpos=home,ctrl=ctrl)
    return mounts


class Pair:
    """Kinematic IK playback for the existing position-driven instrument demos."""

    def __init__(self, model):
        self.model = model
        self.ids = [model.body(k).id for k in TOOL_NAMES]
        self.arms = []
        for name in SIDES:
            joints = [model.joint(f'{name}_joint{i}').id for i in range(1,7)]
            self.arms.append((model.jnt_qposadr[joints], model.jnt_dofadr[joints],
                              model.jnt_range[joints].T,
                              [model.actuator(f'{name}_joint{i}').id for i in range(1,7)]))
        self.jac = np.zeros((6,model.nv))
        self.robot_geoms = np.flatnonzero(model.geom_group == 5)
        model.geom_group[self.robot_geoms] = 2

    def home(self, data):
        key = self.model.key('piper_home')
        data.qpos[:] = key.qpos
        data.qvel[:] = 0.
        data.ctrl[:] = key.ctrl

    def place(self, data, index, target):
        """Solve a fixed-attitude pose at the actual tool tip with bounded joint updates."""
        import mujoco as mj
        m = self.model
        body = self.ids[index]
        q, v, limits, actuators = self.arms[index]
        old = data.qpos[q].copy()
        for _ in range(25):
            mj.mj_kinematics(m,data)
            delta = target-data.xpos[body]
            angular = -Rotation.from_matrix(data.xmat[body].reshape(3,3)).as_rotvec()
            if np.linalg.norm(delta)<1e-7 and np.linalg.norm(angular)<1e-6:
                data.ctrl[actuators] = data.qpos[q]
                data.qvel[v] = 0.
                return
            mj.mj_comPos(m,data)
            mj.mj_jacBody(m,data,self.jac[:3],self.jac[3:],body)
            jac = self.jac[:,v]
            jac[3:] *= .18
            residual = np.r_[delta,.18*angular]
            dq = jac.T@np.linalg.solve(jac@jac.T+1.e-6*np.eye(6),residual)
            data.qpos[q] = np.clip(data.qpos[q]+dq/max(1.,np.max(np.abs(dq))/.32),*limits)
        data.qpos[q] = old
        mj.mj_forward(m,data)
        arm = ('左臂电刀', '右臂吸口')[index]
        raise ValueError(f'PiPER {arm}无法到达目标 {target.round(4)} m，已保留原位。')


def viewpoint(camera, preset=1, aspect=1.6):
    """Preset 1 includes the whole table, 2 both wrists, 3 the anchored posts."""
    azimuth, elevation, distance, height = {
        1: (92., -21., 2.89, .70),
        2: (101., -24., 1.61, 1.055),
        3: (302., -20., 3.26, .65)
    }[preset]
    camera.azimuth, camera.elevation = azimuth, elevation
    camera.distance = distance*max(1., 1.42/aspect)
    camera.lookat[:] = [0., .095, height]
