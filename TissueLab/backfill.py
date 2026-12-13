"""Optional, removable support for the hidden side of a TissueLab scene.

Use the same perspective rays as render.place. One raster cell corresponds
to a ray from the scope, not a column in the final Blender world.
"""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

ORIGIN = np.array([-64., -64.], dtype='f')


def envelope(v, f, step, shape):
    """Rasterize both extremes of a closed mesh without bridging its holes."""
    lo = np.full(shape, np.inf, dtype='f')
    hi = np.full(shape, -np.inf, dtype='f')
    p = np.array(v, dtype='f', copy=True)
    p[:, :2] = (p[:, :2] - ORIGIN) / step
    # Match the deep region compression and the perspective divide in Blender.
    z = p[:, 2]
    z[:] = np.where(z < -178, -178+(z+178)*.55, z)
    z[:] = 1/(1680-z)

    def batch(tri):
        a, b, c = tri.transpose(1, 2, 0)
        l = np.maximum(np.ceil(np.minimum(np.minimum(a, b), c)[:2]), 0)
        h = np.minimum(np.floor(np.maximum(np.maximum(a, b), c)[:2]), np.array(shape)[:, None]-1)
        nx, ny = np.maximum(0, h-l+1).astype(np.int32)
        counts = nx*ny
        end = np.cumsum(counts)
        if not len(end) or not end[-1]:
            return
        if end[-1] > 450000 and len(tri) > 1:
            mid = len(tri)//2
            batch(tri[:mid])
            batch(tri[mid:])
            return
        i = np.repeat(np.arange(len(tri)), counts)
        k = np.arange(end[-1]) - (end-counts)[i]
        x = l[0, i].astype('i') + k//ny[i]
        y = l[1, i].astype('i') + k%ny[i]
        dx, dy = x-a[0,i], y-a[1,i]
        bx, by, bz = b-a
        cx, cy, cz = c-a
        det = (bx*cy-by*cx)[i]
        valid = np.abs(det) > 1.e-10
        det[~valid] = 1.
        u = (dx*cy[i]-dy*cx[i])/det
        w = (dy*bx[i]-dx*by[i])/det
        ok = valid & (u >= -1.e-6) & (w >= -1.e-6) & (u+w <= 1.000001)
        ids = (x[ok], y[ok])
        j = i[ok]
        height = 1680 - 1/(a[2,j]+u[ok]*bz[j]+w[ok]*cz[j])
        np.minimum.at(lo, ids, height)
        np.maximum.at(hi, ids, height)

    for start in range(0, len(f), 60000):
        batch(p[f[start:start+60000]])
    return lo, hi


def build(folder, pitch):
    """Return a separate, closed, shaded mesh or None if there is no gap."""
    step = float(np.clip(pitch, 4, 7))
    shape = tuple((np.ceil([1408/step, 1088/step])+1).astype(int))
    bed = np.full(shape, -np.inf, 'f')
    foot = bed.copy()
    top = bed.copy()
    front = bed.copy()
    # Sample the occlusion mask more densely than the support itself. Otherwise
    # thin creases between adjacent folds can slip between grid lines.
    coverage = np.full(tuple(3*n-2 for n in shape), -np.inf, 'f')
    back = bed.copy()
    for path in sorted(Path(folder).glob('*.npz')):
        with np.load(path) as d:
            kind = str(d['kind'])
            if kind in ('strand', 'support'):
                continue
            if kind == 'bed':
                lo, hi = envelope(d['v'], d['f'], step, shape)
            else:
                lo, hi = envelope(d['v'], d['f'], step/3, coverage.shape)
                np.maximum(coverage, hi, out=coverage)
                lo, hi = lo[::3,::3], hi[::3,::3]
        ok = np.isfinite(hi)
        if kind == 'bed':
            take = ok & (hi > bed)
            bed[take], foot[take] = hi[take], lo[take]
        else:
            # Reach partway inside the hidden surface, without changing
            # the original tissue or crossing its visible surface.
            depth = hi[ok]-lo[ok]
            target = lo[ok]+np.minimum(depth*.62, depth*.32+12)
            top[ok] = np.maximum(top[ok], target)
            back[ok] = np.maximum(back[ok], lo[ok])
            front[ok] = np.maximum(front[ok], hi[ok])
    mask = np.isfinite(bed) & np.isfinite(top) & (top > bed)
    if not np.any(mask & (back > bed+step)):
        return None
    dist = ndi.distance_transform_edt(mask)*step
    valid = dist > step
    if not valid.any():
        return None
    # Fade the perimeter inwards. Never build across exposed background.
    bottom = np.where(mask, bed, 0)
    bottom[mask] -= np.minimum(18, .52*(bed[mask]-foot[mask]))
    height = np.where(mask, top, 0) - bottom
    cap = np.where(mask, front, 0) - bottom
    def blur(a, r):
        return ndi.gaussian_filter(a, r/step, mode='constant')
    def smooth(a, r):
        return blur(a, r)/np.maximum(.0001, blur(mask.astype('f'), r))
    rise = np.maximum(height - 2*step, smooth(height, 15))
    rise = np.minimum(rise, np.maximum(0, cap-1.5*step))
    low = int(np.floor(bottom[valid].min()/step)-5)*step
    high = int(np.ceil((bottom+rise)[valid].max()/step)+5)*step
    levels = np.arange(low, high, step, dtype='f')
    x, y = np.indices(shape, dtype='f')*step
    # Keep the flanks recessed. The scope projection widens at the base.
    # Counteract that spread, leaving the ends of folds readable in profile.
    outer = dist-.6*step
    ix, iy = np.where(mask)
    rim = np.minimum(np.minimum(x-ix.min()*step, ix.max()*step-x),
                     np.minimum(y-iy.min()*step, iy.max()*step-y))
    crown = ndi.maximum_filter(np.where(mask, top, -900), size=2*int(64/step)+1)
    crown = np.maximum(blur(crown, 30), np.percentile(top[mask], 75))
    scale = min(1., min(np.ptp(ix), np.ptp(iy))*step/760)
    # Broaden lower attachment locally under the middle of each flank.
    flank = np.maximum(np.exp(-((x/step-ix.mean()-.12*np.ptp(ix))/(.19*np.ptp(ix)))**2),
                       np.exp(-((y/step-iy.mean())/(.21*np.ptp(iy)))**2))
    mound = np.sin(.03*x+.018*y)*6 + np.cos(.045*y-.022*x)*4
    # Shallow, irregular broad folds to break up the taper of exposed sides.
    midline = -105 + 21*np.sin(x*.009+y*.012) + 10*np.cos(.011*x-.019*y)
    swell = 10 + 7*np.sin(x*.019+y*.014)
    field = np.empty((*shape, len(levels)), dtype='f')
    for k,z in enumerate(levels):
        s = np.clip((z-bottom)/np.maximum(10, rise), 0, 1)
        bridge = np.clip(crown-z, 0, 520)
        inset = scale*(46 + .42*bridge - 48*np.exp(-((z-bottom)/53)**2))
        spread = np.clip((-z + 83)/116, 0, 1)*np.minimum(1., 1.18*flank)
        edge = np.minimum(outer - (1-s)*3 - 4*np.sin(np.pi*s)**2, rim-inset*(1-spread)+scale*mound)
        wave = (4*np.sin(.047*x+.026*y+.023*z) + 4*np.cos(.046*y-.023*z+.016*x) + 6*np.sin(.012*y+.011*x+.06*z))
        channel = np.exp(-((z-midline+34)/19)**2)+.82*np.exp(-((z-midline-62)/15)**2)
        edge += (wave - swell*channel)*np.minimum(dist/24, 1)
        edge -= (11 + 9*np.cos(x*.007-y*.009))*np.exp(-((z-midline-97)/37)**2)
        edge -= (28 + 18*np.cos(x*.012+y*.013))*np.exp(-((z-midline-36)/80)**2)*(1-spread)
        field[:,:,k] = np.minimum(np.minimum(z-bottom, bottom+rise-z), edge)
    # Bounded field smoothing gives a continuous rounded transition at the base.
    np.clip(field, -5*step, 5*step, out=field)
    ndi.gaussian_filter(field, sigma=2.2, output=field)
    # Round small pits on exposed flanks before applying the depth limits.
    rounded = ndi.grey_closing(field, size=(9,9,7), mode='nearest')
    field += .72*ndi.gaussian_filter(rounded-field, 1.85)
    del rounded
    # Keep the smoothed volume behind the locally shallowest occluder
    # even next to thin folds, clipped borders and visible recesses.
    ceiling = ndi.minimum_filter(coverage, size=15)[::3,::3] - 1.6*step
    floor = np.where(mask, foot, 1000)
    for k, z in enumerate(levels):
        limit = np.minimum(ceiling-z, z-floor)
        field[:,:,k] = np.minimum(field[:,:,k], np.maximum(-2*step, limit))
    ndi.gaussian_filter(field, sigma=1.25, output=field)
    field[~valid,:] = np.minimum(-.6*step, field[~valid,:])
    field[[0,-1],:,:] = field[:,[0,-1],:] = field[:,:,[0,-1]] = -step
    components, n = ndi.label(field > 0)
    if not n:
        return None
    size = np.bincount(components.ravel())
    reject = size < 32
    reject[0] = False
    field[reject[components]] = -step
    del components
    if field.max() <= 0:
        return None
    v, f, _, _ = marching_cubes(field, level=0, gradient_direction='descent', allow_degenerate=False)
    v *= step
    v[:,:2] += ORIGIN
    v[:,2] += low
    x, y, z = v.T
    # A subtle flare below the foreground keeps the body seated at the cut
    # edges. Only expand towards a continuous bed at the edge of the frame.
    clear = ndi.distance_transform_edt(np.isfinite(bed))*step
    for axis, length in enumerate((1280,960)):
        for sign in (-1,1):
            d = x if axis==0 else y
            edge_dist = d if sign<0 else length-d
            select = (edge_dist < 52) & (z < -38)
            if not select.any():
                continue
            uv2 = (v[select,:2]-ORIGIN)/step
            pad = 19*np.clip((52-edge_dist[select])/46,0,1)**2*np.clip((-38-z[select])/46,0,1)
            room = ndi.map_coordinates(clear,uv2.T,order=1)
            d[select] += sign*np.minimum(pad,.74*np.maximum(room-step,0))
    # Soft, deep pigment distinct from the foreground and structural base.
    shade = (np.sin(.035*x+.019*y+.028*z)*2 + np.sin(.052*x-.041*y)*2
             + np.cos(.061*y-.044*z)*3 + np.sin(.18*x+.132*y-.113*z)*1.4)
    rng = np.random.default_rng(42)
    for span, amp in [(61, 7), (24, 4), (11, 2.8), (5, 1.7)]:
        shade += amp*ndi.map_coordinates(rng.normal(size=(40,40,40)), v.T/span, mode='grid-wrap')
    mid = -105 + 21*np.sin((x+64)*.009+(y+64)*.012) + 10*np.cos(.011*(x+64)-.019*(y+64))
    shade -= 19*np.exp(-((z-mid+34)/15)**2) + 12*np.exp(-((z-mid-62)/13)**2)
    tint = np.clip((z+210)/280 + .32*np.exp(-((z-mid-10)/39)**2), 0, 1)
    col = (np.array([121,43,44])+tint[:,None]*[46,24,19]+shade[:,None]*[1,.89,.76])/255
    z[:] = np.where(z < -178, -178+(z+178)/.55, z)
    return v.astype('f'), f.astype('i'), np.clip(col, 0, 1).astype('f')
