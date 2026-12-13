"""Procedural supine training manikin. Dimensions are in mm relative to the seat."""
import mujoco as mj
import numpy as np

DECK = 200.0
# The removable abdominal insert is bounded by the ribs, hips and rear shell.
MAX_SIDE, MAX_DEPTH = 208.0, 164.0
GAP = 2.0
POLYMER = (.84, .625, .465, 1)
JOINT = (.32, .31, .30, 1)
SCRUB = (.065, .34, .405, 1)
RIM = (.13, .58, .59, 1)
LINER = (.065, .105, .12, 1)


def insert_dimensions(size):
    """Return opening side, floor elevation (mm) and uniform display scale."""
    if size is None:
        return 164., 134., 1.
    length, width, height = np.asarray(size) * 1000
    span = max(length, width)
    if min(length, width, height) <= 0:
        raise ValueError('组织模型的尺寸无效。')
    scale = min(1., (MAX_SIDE - 2*GAP)/span, (MAX_DEPTH - GAP)/height)
    return span*scale + 2*GAP, DECK - height*scale - GAP, scale


def rise(x):
    """Back cushion plane above the horizontal seat, matching table.xml."""
    return np.maximum(0., (-x - 284.)*np.tan(np.deg2rad(13)) + 2.26)


def profile(stations, x):
    """Cubic interpolation of measured sections with no overshoot at extrema."""
    s = np.asarray(stations, dtype=float)
    t, values = s[:, 0], s[:, 1:]
    delta = np.diff(values, axis=0) / np.diff(t)[:, None]
    gradient = np.zeros_like(values)
    a, b = delta[:-1], delta[1:]
    np.divide(2*a*b, a+b, out=gradient[1:-1], where=a*b > 0)
    k = np.clip(np.searchsorted(t, x)-1, 0, len(t)-2)
    h = (t[k+1]-t[k])[:, None]
    u = np.clip((x-t[k])[:, None]/h, 0, 1)
    return (values[k] + (values[k+1]-values[k])*u*u*(3-2*u)
            + h*u*(1-u)*((1-u)*gradient[k]-u*gradient[k+1])).T


def samples(stations, steps=5):
    axis = np.asarray(stations)[:, 0]
    return np.r_[np.linspace(axis[:-1], axis[1:], steps, endpoint=False).T.ravel(), axis[-1]]


def grid(rows, columns):
    v = np.arange(rows*columns).reshape(rows, columns)
    a, b = v[:-1].ravel(), np.roll(v[:-1], -1, axis=1).ravel()
    return np.vstack([np.c_[a, a+columns, b+columns], np.c_[a, b+columns, b]])


def face_relief(x, y):
    """Moulded brow, closed lids, cheekbones, nose, lips and chin."""
    def bump(u, v, w, h):
        return np.exp(-((x-u)/w)**2 - ((abs(y)-v)/h)**2)
    return (5*bump(-687, 31, 10, 20) - 7*bump(-669, 31, 12, 20)
            + 5*bump(-666, 32, 6, 13) + 6*bump(-645, 43, 20, 20)
            + 12*bump(-652, 0, 24, 10) + 19*bump(-636, 0, 11, 11)
            + 7*bump(-633, 12, 6, 6) + 5*bump(-613, 6, 4, 16)
            + 5*bump(-605, 0, 5, 19) + 8*bump(-583, 0, 10, 22))


class Mannequin:
    def __init__(self, spec, side, floor, lining=None):
        self.spec = spec
        spec.add_material(name='moulding', specular=.18, shininess=.29)
        spec.add_material(name='fabric', specular=.065, shininess=.18)
        self.body = spec.worldbody.add_body(name='mannequin', pos=spec.site('table_center').pos)
        self.half, self.floor = side/2, floor
        self.body.add_site(name='abdomen_floor', pos=[0, 0, floor/1000], size=[.001]*3,
                           rgba=[0, 0, 0, 0])
        self.trunk(lining)
        self.head()
        for sign in (-1, 1):
            self.arm(sign)
            self.leg(sign)
        # A fixed overhead view can be selected in the viewer using ].
        self.body.add_camera(name='abdomen', pos=[0, 0, .20 + max(side, 60)*.002],
                             fovy=36, xyaxes=[1, 0, 0, 0, 1, 0])

    def geom(self, kind, color, **params):
        finish = 'moulding' if color == POLYMER else 'fabric'
        self.body.add_geom(type=kind, material=finish, rgba=color, contype=0, conaffinity=0,
                           mass=0, **params)

    def box(self, center, size, color, name=''):
        self.geom(mj.mjtGeom.mjGEOM_BOX, color, name=name,
                  pos=np.array(center)/1000, size=np.array(size)/2000)

    def oval(self, center, radii, color=POLYMER):
        self.geom(mj.mjtGeom.mjGEOM_ELLIPSOID, color,
                  pos=np.array(center)/1000, size=np.array(radii)/1000)

    def tube(self, points, radius, color):
        for a, b in zip(points, points[1:]):
            self.geom(mj.mjtGeom.mjGEOM_CAPSULE, color,
                      fromto=np.r_[a, b]/1000, size=[radius/1000, 0, 0])

    def mesh(self, name, vertices, faces, color):
        self.spec.add_mesh(name=name, uservert=(vertices.ravel()/1000).tolist(),
                           userface=faces.ravel().tolist(), smoothnormal=True,
                           inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        self.geom(mj.mjtGeom.mjGEOM_MESH, color, name=name, meshname=name)

    def loft(self, name, stations, color=POLYMER, *, sign=1, foot=False, face=False):
        # Each station gives longitudinal coordinate, lateral centre, low, high,
        # and lateral radius. The foot profile runs upward from heel to toes.
        n = 88 if face else 32
        x = samples(stations, 9 if face else 5)
        mid, low, high, radius = profile(stations, x)
        theta = np.arange(n)*2*np.pi/n
        y = mid[:, None] + radius[:, None]*np.sin(theta)
        z = low[:, None] + (high-low)[:, None]*(1+np.cos(theta))/2
        xx = np.broadcast_to(x[:, None], y.shape)
        if face:
            z += face_relief(xx, y)*np.clip(np.cos(theta)*2, 0, 1)
        if foot:
            vertices = np.stack([-z, y*sign, xx], axis=-1)
        else:
            vertices = np.stack([xx, y*sign, z+rise(xx)], axis=-1)
        k = np.arange(1, n-1)
        caps = np.c_[np.zeros_like(k), k, k+1]
        faces = np.vstack([grid(len(x), n), caps, caps[:, ::-1]+n*(len(x)-1)])
        if sign < 0:
            faces = faces[:, ::-1]
        self.mesh(name, vertices, faces, color)

    def shell(self, name, sections, color, opening=False):
        # Flat central strip bounded by elliptical flanks and a continuous back.
        # Profile columns are x, low, high, half width and flat half width.
        h = self.half
        x = samples(sections)
        if opening:
            x = np.unique(np.r_[x, -h, h])
        low, top, width, flat = profile(sections, x)
        a = np.linspace(0, np.pi, 33)
        flank = flat[:, None]+(width-flat)[:, None]*np.sin(a)
        depth = low[:, None]+(top-low)[:, None]*(1+np.cos(a))/2
        rim = np.minimum(h, flat*.97)
        y = np.c_[-rim, rim, flank, -flank[:, ::-1]]
        z = np.c_[top, top, depth, depth[:, ::-1]] + rise(x)[:, None]
        vertices = np.stack([np.broadcast_to(x[:, None], y.shape), y, z], axis=-1)
        n = y.shape[1]
        faces = grid(len(x), n)
        if opening:
            # Omit both triangles of each strip crossing the opening.
            faces = faces[(faces[:, 0] % n != 0) | (x[faces[:, 0]//n] < -h)
                          | (x[faces[:, 0]//n] >= h)]
        # Close the two ends using a vertex midway down the flank.
        k = np.arange(1, n-1)
        caps = (np.c_[np.zeros_like(k), k, k+1]+18) % n
        self.mesh(name, vertices, np.vstack([faces, caps, caps[:, ::-1]+n*(len(x)-1)]), color)

    def trunk(self, lining):
        h, base = self.half, self.floor
        self.shell('torso', [
            (-523, 46, 126, 65, 27), (-505, 24, 154, 136, 48), (-473, 8, 177, 174, 60),
            (-415, 1, 205, 177, 48), (-344, 0, 217, 166, 43), (-260, 4, 211, 159, 52),
            (-180, 10, 202, 150, 85), (-117, 12, DECK, 147, 109), (0, 7, DECK, 143, 109),
            (116, 2, DECK, 155, 109), (121, 3, 197, 154, 107)], POLYMER, opening=True)
        wall = LINER
        if lining is not None:
            from lining import add_lining
            wall = add_lining(self.spec, self.body, lining, h, base, DECK)
        self.box([0, 0, base-2], [2*h, 2*h, 4], wall, 'insert_floor')
        for sign in (-1, 1):
            for axis in (0, 1):
                def strip(distance, width, length, z, thickness, color):
                    center, size = [0, 0, z], [length, length, thickness]
                    center[axis], size[axis] = sign*distance, width
                    self.box(center, size, color)
                strip(h+1, 2, 2*h+4, (DECK+base)/2, DECK-base, wall)
                if lining is None:
                    strip(h+2.5, 5, 2*h+10 if axis == 0 else 2*h, DECK+.6, 1.6, RIM)
        # Pelvic cover, its two leg openings continue into the short sleeves.
        self.shell('waistband', [(115, 1, 201, 156, 110), (119, 0, 203, 158, 110),
                                 (131, 0, 201, 160, 110)], RIM)
        self.shell('pelvis_cover', [(130, 1, 200, 159, 109), (156, 0, 198, 166, 102),
                                    (192, 1, 181, 168, 95), (224, 9, 152, 153, 84),
                                    (244, 34, 108, 98, 26)], SCRUB)

    def head(self):
        self.loft('neck', [(-633, 0, 45, 122, 42), (-579, 0, 32, 142, 57),
                           (-534, 0, 30, 138, 61), (-494, 0, 22, 144, 83)])
        skull = [(-806, 0, 80, 113, 8), (-799, 0, 49, 142, 34), (-779, 0, 19, 167, 60),
                 (-745, 0, 3, 182, 76), (-713, 0, 0, 183, 81), (-681, 0, 4, 179, 79),
                 (-654, 0, 20, 177, 75), (-630, 0, 41, 175, 68), (-607, 0, 72, 174, 58),
                 (-584, 0, 110, 170, 42), (-570, 0, 133, 158, 23), (-567, 0, 142, 150, 7)]
        self.loft('head', skull, face=True)

        def line(x, y, radius, color):
            _, low, high, width = profile(skull, x)
            z = low+(high-low)*(1+np.sqrt(1-(y/width)**2))/2 + face_relief(x, y) + rise(x)
            self.tube(np.c_[x, y, z], radius, color)
        t = np.linspace(-1, 1, 11)
        for sign in (-1, 1):
            self.oval([-662, sign*78, 96+rise(-662)], [28, 11, 17])
            self.oval([-662, sign*86, 100+rise(-662)], [17, 4, 10], (.61, .4, .29, 1))
            line(-665+2*(1-t*t), sign*(31+13*t), 1.1, (.22, .14, .11, 1))
            line(-685+4*t*t, sign*(33+19*t), 1.9, (.45, .30, .20, 1))
        line(-609+1.1*np.cos(2*np.pi*t), 22*t, 1.1, (.51, .26, .21, 1))

    def arm(self, sign):
        suffix = '_left' if sign == 1 else '_right'
        def limb(name, sections, color=POLYMER):
            self.loft(name+suffix, sections, color, sign=sign)
        limb('upper_arm', [(-495, 174, 69, 119, 24), (-471, 184, 28, 151, 50),
                           (-436, 192, 15, 152, 59), (-386, 198, 10, 135, 53),
                           (-316, 205, 5, 116, 49), (-232, 211, 2, 96, 42),
                           (-181, 214, 2, 82, 38), (-163, 215, 9, 78, 36)])
        self.oval([-160, sign*215, 43], [32, 37, 37], JOINT)
        limb('forearm', [(-154, 215, 8, 78, 36), (-128, 216, 2, 91, 41),
                          (-87, 215, 1, 95, 42), (-26, 211, 4, 83, 36),
                          (49, 205, 8, 69, 28), (98, 202, 10, 64, 24)])
        limb('wrist', [(96, 202, 10, 64, 24), (104, 202, 10, 64, 24)], JOINT)
        limb('palm', [(104, 202, 10, 64, 24), (131, 203, 3, 76, 27),
                      (167, 204, 1, 78, 24), (193, 204, 6, 74, 17)])
        for i, length in enumerate((54, 70, 78, 69)):
            z = 12 + i*17
            limb('finger'+str(i), [(184, 204, z-8, z+9, 12),
                                  (205, 204, z-8, z+8, 10),
                                  (187+length*.72, 200, z-8, z+7, 8),
                                  (187+length, 191, z-6, z+3, 5)])
        limb('thumb', [(132, 199, 53, 73, 13), (155, 190, 64, 87, 13),
                       (182, 181, 73, 91, 11), (205, 179, 72, 85, 6)])

    def leg(self, sign):
        suffix = '_left' if sign == 1 else '_right'
        def limb(name, sections, color=POLYMER):
            self.loft(name+suffix, sections, color, sign=sign)
        limb('shorts', [(150, 79, 2, 168, 80), (202, 83, 1, 175, 82),
                        (263, 90, 1, 167, 78), (337, 97, 5, 155, 72)], SCRUB)
        limb('hem', [(334, 97, 4, 156, 73), (344, 98, 5, 155, 73)], RIM)
        limb('thigh', [(337, 98, 6, 154, 70), (402, 101, 10, 147, 63),
                       (473, 104, 14, 123, 52), (515, 106, 14, 120, 49),
                       (531, 106, 19, 119, 46)])
        self.oval([537, sign*106, 66], [37, 46, 48], JOINT)
        limb('lower_leg', [(544, 106, 18, 118, 46), (563, 106, 13, 120, 50),
                           (621, 109, 2, 115, 55), (681, 111, 0, 114, 56),
                           (758, 113, 8, 102, 44), (838, 115, 16, 91, 33),
                           (881, 117, 11, 89, 34), (899, 117, 8, 84, 34)])
        self.loft('foot'+suffix, [(1, 118, -951, -913, 20), (14, 118, -965, -891, 33),
                                  (54, 119, -968, -864, 37), (91, 120, -951, -863, 36),
                                  (128, 127, -933, -869, 36), (182, 138, -924, -868, 48),
                                  (207, 141, -923, -877, 51), (222, 141, -918, -885, 42)],
                  sign=sign, foot=True)
        for i, length in enumerate((29, 27, 23, 19, 14)):
            self.oval([902, sign*(104+i*19), 220-i*2], [15-i, 12-i, length])
