"""Sample compiled tissue triangles in metres, retaining exact contact coordinates."""

import json
import zipfile
from hashlib import sha256
from pathlib import Path

import numpy as np


def labels(path):
    path = Path(path)
    try:
        if path.suffix.lower() == '.zip':
            with zipfile.ZipFile(path) as archive:
                key = (
                    'mujoco/manifest.json'
                    if 'mujoco/manifest.json' in archive.namelist()
                    else 'manifest.json'
                )
                manifest = json.loads(archive.read(key))
        else:
            folder = path if path.is_dir() else path.parent
            if (folder / 'mujoco/scene.xml').exists():
                folder /= 'mujoco'
            manifest = json.loads((folder / 'manifest.json').read_text())
        return {p['key']: p['name'] for p in manifest['parts']}
    except (OSError, KeyError, ValueError, TypeError):
        return {}


class SurfaceSampler:
    def __init__(self, scene, path):
        import mujoco as mj

        self.model, self.data = m, d = scene.model, scene.data
        self.origin = scene.origin.copy()
        self.axis = scene.film.axis.copy()
        self.bed, self.hits = scene.film.bed, scene.tissue_hits
        self.registry, self.meshes, self.tables = {}, {}, {}
        names = labels(path)
        digest = sha256()
        for g in np.where(m.geom_bodyid == m.body('tissuelab').id)[0]:
            if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mid = int(m.geom_dataid[g])
            key = m.geom(g).name or f'geom_{g}'
            va, fa = m.mesh_vertadr[mid], m.mesh_faceadr[mid]
            vertices = m.mesh_vert[va : va + m.mesh_vertnum[mid]]
            faces = m.mesh_face[fa : fa + m.mesh_facenum[mid]]
            rot, pos = d.geom_xmat[g].reshape(3, 3).copy(), d.geom_xpos[g].copy()
            self.meshes[key] = vertices, faces, rot, pos
            self.registry[key] = {
                'name': names.get(key, key),
                'geom_id': int(g),
                'mesh_id': mid,
                'mesh': m.mesh(mid).name,
                'visible_cells': int((self.hits == g).sum()),
            }
            digest.update(key.encode())
            for buf in (vertices, faces, rot, pos):
                digest.update(buf.tobytes())
        for buf in (self.axis, self.hits, np.round(self.bed, 6)):
            digest.update(buf.tobytes())
        self.version = digest.hexdigest()
        # Exclude the two moving mocap tools and the changing blood film from validation rays.
        self.skip = m.body_mocapid[m.geom_bodyid] >= 0
        if scene.piper:
            self.skip[scene.piper.robot_geoms] = True
        self.skip[m.geom('blood_film').id] = True

    def ray(self, start, direction):
        import mujoco as mj

        hit = np.array([-1], dtype=np.int32)
        groups = self.model.geom_group
        old = groups[self.skip]
        try:
            groups[self.skip] = 5
            dist = mj.mj_ray(
                self.model,
                self.data,
                np.asarray(start, float),
                np.asarray(direction, float),
                np.array([1, 1, 1, 1, 1, 0], np.uint8),
                True,
                -1,
                hit,
            )
        finally:
            groups[self.skip] = old
        if dist < 0 or hit[0] < 0:
            return None, None
        return int(hit[0]), np.asarray(start) + dist * np.asarray(direction)

    def cell(self, point):
        xy = np.asarray(point) * 1000 - self.origin
        return tuple(int(np.argmin(abs(self.axis - v))) for v in xy[1::-1])

    def contact(self, key, face, bary):
        """Reconstruct a point from a mesh-local triangle and verify first visible hit."""
        if key not in self.meshes:
            raise ValueError(f'未知组织 {key}')
        vertices, faces, rot, pos = self.meshes[key]
        bary = np.asarray(bary, float)
        if (
            type(face) is not int
            or not 0 <= face < len(faces)
            or bary.shape != (3,)
            or np.any(bary < -1e-8)
            or not np.isclose(bary.sum(), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError('三角面编号或重心坐标无效。')
        a, b, c = vertices[faces[face]].astype(float)
        normal = rot @ np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-16 or normal[2] < 0.25 * length:
            raise ValueError('请选择朝上且坡度较缓的组织表面。')
        normal /= length
        local = bary @ [a, b, c]
        point = rot @ local + pos
        info = self.registry[key]
        cell = self.cell(point)
        if (
            np.max(abs(point[:2] * 1000 - self.origin[:2])) > self.axis[-1]
            or self.hits[cell] != info['geom_id']
            or abs(self.bed[cell] - point[2] * 1000) > 1.65
        ):
            raise ValueError('接触点在组织边缘、组织之外或落差过大。')
        hit, top = self.ray(point + [0, 0, 0.3], [0, 0, -1])
        if hit != info['geom_id'] or np.linalg.norm(top - point) > 2e-6:
            raise ValueError('接触点被其他表面遮挡。')
        return {
            'organ': key,
            'geom_id': info['geom_id'],
            'mesh': info['mesh'],
            'mesh_id': info['mesh_id'],
            'face': face,
            'barycentric': bary.tolist(),
            'local_position': local.tolist(),
            'position': point.tolist(),
            'normal': normal.tolist(),
            'emission_position': (point + normal * 0.00005).tolist(),
        }

    def pick(self, start, direction):
        """Convert a click in a calibrated camera to the nearest visible triangle."""
        g, point = self.ray(start, direction)
        key = next((k for k, v in self.registry.items() if v['geom_id'] == g), None)
        if key is None:
            raise ValueError('请点击可见组织。')
        vertices, faces, rot, pos = self.meshes[key]
        p = rot.T @ (point - pos)
        tri = vertices[faces]
        candidates = np.flatnonzero(((tri.min(1) - 1e-7 <= p) & (p <= tri.max(1) + 1e-7)).all(1))
        for i in candidates:
            a, b, c = tri[i].astype(float)
            uv = np.linalg.lstsq(np.stack((b - a, c - a), axis=1), p - a, rcond=None)[0]
            bary = np.r_[1 - uv.sum(), uv]
            if min(bary) >= -1e-8 and np.linalg.norm(bary @ tri[i] - p) < 2e-6:
                return self.contact(key, int(i), bary)
        raise ValueError('未命中可用三角面，请避开狭窄边缘。')

    def _table(self, key):
        if key not in self.tables:
            vertices, faces, rot, _pos = self.meshes[key]
            a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
            cross = np.cross(b - a, c - a)
            weights = np.linalg.norm(cross, axis=1)
            weights[cross @ rot[2] < 0.25 * weights] = 0.0
            self.tables[key] = np.cumsum(weights)
        return self.tables[key]

    def sample(self, rng, organ, previous, difficulty):
        keys = [k for k, v in self.registry.items() if v['visible_cells'] and (not organ or k == organ)]
        if not keys:
            raise ValueError(f'指定组织没有可见表面，请检查组织名称 {organ or ""}。')
        # Choose an organ by its exposed footprint, then use true 3-D triangle areas.
        weights = np.array([self.registry[k]['visible_cells'] for k in keys], float)
        taken = {e['organ'] for e in previous}
        if difficulty == 'hard':
            weights *= [0.12 if k in taken else 1 for k in keys]
        elif difficulty == 'easy':
            weights *= [8 if k in taken else 1 for k in keys]
        weights /= weights.sum()
        prior = np.array([e['position'] for e in previous])
        for trial in range(1800):
            key = str(rng.choice(keys, p=weights))
            cdf = self._table(key)
            if not len(cdf) or cdf[-1] == 0:
                continue
            face = int(np.searchsorted(cdf, rng.random() * cdf[-1], side='right'))
            u, v = rng.random(2)
            u = np.sqrt(u)
            try:
                item = self.contact(key, face, [1 - u, u * (1 - v), u * v])
            except ValueError:
                continue
            if len(prior):
                distances = np.linalg.norm(prior[:, :2] - np.array(item['position'])[:2], axis=1) * 1000
                desired = {'easy': 4.0, 'medium': 13.0, 'hard': 25.0}[difficulty]
                if distances.min() < max(
                    2.0, min(desired, self.axis[-1] * 0.38) * (0.55 if trial > 600 else 1.0)
                ):
                    continue
                if difficulty == 'easy' and distances.min() > 24 and trial < 350:
                    continue
            return item
        raise ValueError('指定组织没有足够的可见采样面，请减少事件数量或更换组织。')
