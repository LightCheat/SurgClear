"""Run a visual bleeding demo on a TissueLab insert in the MuJoCo manikin."""
import numpy as np

from bleeding_demo import DemoScene, GRID, demo_parser, run_demo
from blood_flow import SurfaceFilm


NAME = 'blood_film'


def add_film(spec, axis, dynamic=False):
    """Reserve a non-contact mesh and a colour ramp controlled by local depth."""
    import mujoco as mj

    x, y = np.meshgrid(axis, axis)
    vertices = np.stack([x, y, np.zeros_like(x)], axis=-1)
    a = np.arange(GRID**2).reshape(GRID, GRID)[:-1, :-1].ravel()
    faces = np.vstack([np.c_[a, a+1, a+GRID+1], np.c_[a, a+GRID+1, a+GRID]])
    spec.add_mesh(name=NAME, uservert=vertices.ravel().tolist(), userface=faces.ravel().tolist(),
                  usertexcoord=[.5, .5]*GRID**2, smoothnormal=True,
                  inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    # Thin streaks are brighter than deep pools. No tissue textures are replaced.
    ramp = np.linspace([178, 10, 23], [75, 2, 10], 128)
    # A square palette retains both colour axes under texture minification.
    glint = np.linspace(0, 1, 128)[:, None, None]**2
    palette = (ramp*(1-glint) + [245, 196, 185]*glint).astype('uint8')
    if dynamic:
        palette = np.zeros((GRID, GRID, 3), dtype='uint8')
    spec.add_texture(name=NAME, type=mj.mjtTexture.mjTEXTURE_2D,
                     width=palette.shape[1], height=palette.shape[0],
                     nchannel=3, data=palette.ravel().tolist())
    spec.add_material(name=NAME, textures=['', NAME], specular=.55, shininess=.72)
    center = spec.site('table_center').pos.copy()
    center[2] += .17
    spec.worldbody.add_geom(name=NAME, type=mj.mjtGeom.mjGEOM_MESH, meshname=NAME,
                            pos=center, material=NAME, group=5, contype=0, conaffinity=0, mass=0)
    return faces


class BloodScene(DemoScene):
    state_type = SurfaceFilm

    def add_effect(self, spec):
        self.faces = add_film(spec, self.axis)

    def setup(self, bed, pos):
        model, data = self.model, self.data
        model.geom_group[model.geom(NAME).id] = 0
        spacing = (self.axis[1]-self.axis[0])*1000
        self.film = self.state_type(bed, spacing, pos, self.rate, self.rim)
        mid = self.mesh_id = model.mesh(NAME).id
        g = data.geom(NAME)
        self.rotation = g.xmat.reshape(3, 3).copy()
        self.origin_z = g.xpos[2]*1000
        self.vi = slice(model.mesh_vertadr[mid], model.mesh_vertadr[mid]+GRID**2)
        self.ni = slice(model.mesh_normaladr[mid], model.mesh_normaladr[mid]+GRID**2)
        self.ti = slice(model.mesh_texcoordadr[mid], model.mesh_texcoordadr[mid]+GRID**2)
        self.fi = slice(model.mesh_faceadr[mid], model.mesh_faceadr[mid]+len(self.faces))
        self.base = model.mesh_vert[self.vi].copy()
        self.update_mesh()

    def clear_effect(self):
        self.film.reset()
        self.update_mesh()

    def advance(self, n):
        import mujoco as mj
        mj.mj_step(self.model, self.data, nstep=n)
        self.film.bleeding = self.bleeding
        self.film.advance(n*self.model.opt.timestep)

    def update_mesh(self):
        """Move the liquid sheet in world Z and set UVs from film thickness."""
        f, m = self.film, self.model
        visible = np.maximum(f.depth, f.trace*.28)
        wet = visible > .025
        z = f.bed + f.depth + np.clip(15*(visible-.019), -.35, .37)
        # MuJoCo pre-rotates compiled mesh vertices into the inertia frame.
        dz = (z.ravel()-self.origin_z)*.001
        m.mesh_vert[self.vi] = self.base + dz[:, None]*self.rotation[2]
        gy, gx = np.gradient(z, f.dx)
        normal = np.stack([-gx, -gy, np.ones_like(z)], axis=-1).reshape(-1, 3)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        m.mesh_normal[self.ni] = normal @ self.rotation
        self.update_color(visible, normal)
        # Collapse dry triangles to avoid any red sheet crossing dry crevices.
        active = wet.ravel()[self.faces].any(axis=1)
        m.mesh_face[self.fi] = self.faces*active[:, None]

    def update_color(self, visible, normal):
        m = self.model
        m.mesh_texcoord[self.ti, 0] = .02+.96*(1-np.exp(-visible.ravel()/2.7))
        # Approximate the fixed surgical lamp in the overhead camera.
        light = np.maximum(normal @ [-.19, -.18, .965], 0.)
        m.mesh_texcoord[self.ti, 1] = .018+.62*light**42

    def report(self):
        f = self.film
        print(f'{f.time:.2f} s  累计出血 {f.emitted_ml:.3f} mL  '
              f'场内 {f.volume_ml:.3f} mL  溢出 {f.overflow_ml:.3f} mL')


if __name__ == '__main__':
    run_demo(demo_parser('方案 1 · 组织表面液膜与积血演示', .85), BloodScene)
