"""Fit a continuous, textured abdominal lining to a compiled TissueLab insert."""
import mujoco as mj
import numpy as np

# Samples follow the four edges counterclockwise, with a common corner vertex.
STEPS = 128
DEFAULT_RGB = np.array([145., 59., 51.])


def _edge_colors(model, data, hits, points):
    """Sample the TissueLab MSH vertex UVs near each world-space contact."""
    colors = np.tile(DEFAULT_RGB, (len(hits), 1))
    for i in np.unique(hits[hits >= 0]):
        selected = hits == i
        mat, mesh = model.geom_matid[i], model.geom_dataid[i]
        tint = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[i]
        if np.ptp(tint[:3]) > .02:
            colors[selected] = tint[:3]*255
        if mat < 0 or mesh < 0:
            continue
        tex = model.mat_texid[mat, mj.mjtTextureRole.mjTEXROLE_RGB]
        count = model.mesh_vertnum[mesh]
        if tex < 0 or model.mesh_texcoordnum[mesh] != count:
            continue
        # The exported meshes have one texture coordinate per vertex. A bounded
        # sample avoids scanning millions of repeated UV seam vertices per ray.
        sample = np.arange(0, count, max(1, count//16000))
        verts = model.mesh_vert[model.mesh_vertadr[mesh]+sample]
        local = (points[selected]-data.geom_xpos[i]) @ data.geom_xmat[i].reshape(3, 3)
        nearest = []
        for point in local:
            delta = verts-point
            nearest.append(np.einsum('ij,ij->i', delta, delta).argmin())
        uv = model.mesh_texcoord[model.mesh_texcoordadr[mesh]+sample[nearest]]
        w, h, channels = model.tex_width[tex], model.tex_height[tex], model.tex_nchannel[tex]
        x, y = (np.clip(uv, 0, .999999)*[w, h]).astype(int).T
        start = model.tex_adr[tex]+(y*w+x)*channels
        if channels >= 3:
            colors[selected] = model.tex_data[start[:, None]+np.arange(3)]
    return colors


def contact_ring(model, low, high, scale):
    """Cast horizontal rays from all four sides to find the outermost tissue."""
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    t = np.linspace(-1, 1, STEPS, endpoint=False)
    one = np.ones_like(t)
    edges = np.vstack([np.c_[one, t], np.c_[-t, one], np.c_[-one, -t], np.c_[t, -one]])
    center = (low+high)/2
    radius = max((high-low)[:2])*.51
    heights = np.linspace(low[2], high[2], 41)[1:-1]
    points = np.tile(center, (len(edges), 1))
    points[:, 2] = low[2]
    hits = np.full(len(edges), -1, dtype=np.int32)
    geom = np.empty(1, np.int32)
    eligible = ((model.body_rootid[model.geom_bodyid] == model.body('tissuelab').id)
                & (model.geom_type == mj.mjtGeom.mjGEOM_MESH))
    for j, edge in enumerate(edges):
        origin = center.copy()
        origin[:2] += radius*edge
        direction = np.r_[-edge/np.linalg.norm(edge), 0.]
        closest = radius*np.linalg.norm(edge)
        for height in heights:
            origin[2] = height
            distance = mj.mj_ray(model, data, origin, direction, None, True, -1, geom)
            if 0 <= distance < closest and eligible[geom[0]]:
                closest = distance
                points[j] = origin+direction*distance
                hits[j] = geom[0]
    # Reach over the bevel of the outer support. Probe the same mesh from
    # above so an overlying organ won't pull the liner across the operating area.
    down = np.array([0., 0., -1.])
    for j in np.flatnonzero(hits >= 0):
        start = points[j].copy()
        inset = min(.006/scale, .09*np.max(np.abs(start[:2]-center[:2])))
        start[:2] -= edges[j]*inset
        start[2] = high[2]+.001
        distance = mj.mj_rayMesh(model, data, hits[j], start, down)
        if distance >= 0:
            start[2] -= distance
            points[j] = start
    colors = _edge_colors(model, data, hits, points)
    center[2] = low[2]
    return edges, (points-center)*(scale*1000), colors


def _smooth(a, passes):
    for _ in range(passes):
        a = (np.roll(a, 1, axis=0)+2*a+np.roll(a, -1, axis=0))*.25
    return a


def add_lining(spec, body, ring, half, floor, deck):
    """Loft the rim down to the measured contour. Coordinates below are mm."""
    edge, points, rgb = ring
    count = len(edge)
    angle = np.arange(count)[None, :]*(2*np.pi/count)
    radius = np.abs(points[:, :2]).max(axis=1)
    height = points[:, 2]
    # Taper into the edge rather than stopping short of it. Any unsampled
    # sectors fall back to the base, leaving the middle of the insert open.
    radius = np.maximum(radius, half*.035)
    depth = deck-floor-height
    arc = np.linspace(0, np.pi/2, 42)[:, None]
    u = 1-np.cos(arc)
    v = np.sin(arc)
    r = half+(radius-half)*u
    z = deck-depth*v
    # Low folds are strongest where there is space between wall and tissue.
    wave = (np.sin(13*angle+4*v)+.52*np.sin(27*angle-7*v)+.22*np.sin(49*angle+11*v))
    relief = np.minimum(np.minimum(2.3, (half-radius)*.16), depth*.3)*np.sin(2*arc)
    r -= relief*(1+.45*wave)
    z += .4*relief*wave
    # Rounded lip, measured seam, then a small overlap below the seam.
    lip = min(3., half*.05)
    r = np.vstack([np.full(count, half+lip), np.full(count, half+lip*.4),
                   r, radius*.983, radius*.975])
    z = np.vstack([np.full(count, deck+.1), np.full(count, deck+.35*lip),
                   z, floor+height*.98, np.full(count, floor)])
    vertices = np.dstack((r[:, :, None]*edge, z))
    rows = len(r)
    idx = np.arange(rows*count).reshape(rows, count)
    a, b = idx[:-1].ravel(), np.roll(idx[:-1], -1, axis=1).ravel()
    faces = np.vstack([np.c_[a, b, b+count], np.c_[a, b+count, a+count]])

    # Periodic texture anchored to local edge samples, with subtle variations
    # across the wall. Wrap UVs only at the final column.
    rgb = _smooth(rgb, 10)
    height_px = 128
    t = np.linspace(0, 1, height_px)[:, None]
    pattern = 1 + .26*(1-t) + .065*np.sin(16*angle+7*t) + .045*np.cos(37*angle-14*t)
    pattern += .027*np.sin(53*angle+20*t+2*np.sin(23*angle+10*t))
    pattern += np.random.default_rng(42).normal(0, .015, pattern.shape)
    texture = np.clip(rgb[None, :, :]*pattern[:, :, None], 0, 255).astype('uint8')
    spec.add_texture(name='lining_color', type=mj.mjtTexture.mjTEXTURE_2D, nchannel=3,
                     width=count, height=height_px, data=texture.ravel().tolist())
    spec.add_material(name='lining_finish', textures=['', 'lining_color'],
                      specular=.28, shininess=.54)
    uv = np.stack(np.meshgrid((np.arange(count+1)+.5)/count,
                              np.linspace(.01, .99, rows)), axis=-1)
    corners = np.arange(rows*(count+1)).reshape(rows, count+1)[:-1, :-1].ravel()
    uv_faces = np.vstack([np.c_[corners, corners+1, corners+count+2],
                          np.c_[corners, corners+count+2, corners+count+1]])
    spec.add_mesh(name='lining', uservert=(vertices.ravel()/1000).tolist(),
                  userface=faces.ravel().tolist(), usertexcoord=uv.ravel().tolist(),
                  userfacetexcoord=uv_faces.ravel().tolist(), smoothnormal=True,
                  inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body.add_geom(name='abdominal_lining', type=mj.mjtGeom.mjGEOM_MESH, meshname='lining',
                  material='lining_finish', contype=0, conaffinity=0, mass=0)
    return (*np.median(rgb, axis=0)/255, 1.)
