"""MuJoCo bridge to the local CPU PBF and weakly compressible SPH solvers."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from suction_state import VirtualBlood


@lru_cache(maxsize=1)
def load_solver():
    root = Path(__file__).resolve().parent
    src = root/'fluid/solver.cpp'
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    cache = root/'.local/fluid'
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = cache/f'solver-{key}.so'
    if not library.exists():
        compiler = shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            raise OSError('首次运行方案 3 需要支持 C++17 的 g++ 或 clang++。')
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            output = Path(folder)/'solver.so'
            result = subprocess.run([compiler, '-std=c++17', '-O3', '-fPIC', '-shared',
                                     str(src), '-o', str(output)], capture_output=True, text=True)
            if result.returncode:
                raise OSError(f'流体求解器编译失败\n{result.stderr}')
            output.replace(library)
    func = ctypes.CDLL(str(library)).fluid_step
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    i, d = ctypes.c_int, ctypes.c_double
    func.argtypes = [i, i, d, array, i, d, array, array, array, array]
    func.restype = i
    return func


class FluidBlood(VirtualBlood):
    """Common emitter, volume accounting, suction and surface reconstruction."""

    def __init__(self, bed, spacing, source, rate, rim):
        self.solver = load_solver()
        if bed.ndim != 2 or bed.shape[0] != bed.shape[1] or len(bed) < 2 or spacing <= 0:
            raise ValueError('流体求解器需要带正间距的方形高度图。')
        super().__init__(np.ascontiguousarray(bed, dtype=np.float64), spacing, source, rate, rim,
                         parcel_ml=.0022)
        self.emit_sites = np.array([np.r_[self.source_xy, self.source_z]])

    def reset(self):
        super().reset()
        self.density = np.zeros_like(self.volumes)

    def advance(self, dt):
        # Each 10 ms source interval contains multiple native fluid substeps.
        self.time += dt
        if self.bleeding and self.rate > 0:
            self.emit(dt)
        ids = np.flatnonzero(self.active)
        if not len(ids):
            return
        if len(self.density) != len(self.volumes):
            self.density = np.zeros_like(self.volumes)
        xyz, velocity = self.xyz[ids], self.velocity[ids]
        density = np.empty(len(ids))
        status = self.solver(self.use_sph, len(ids), dt, self.bed, len(self.bed), self.dx,
                             xyz, velocity, self.volumes[ids], density)
        if status:
            raise ValueError(f'粒子求解失败，状态码 {status}。')
        self.xyz[ids], self.velocity[ids], self.density[ids] = xyz, velocity, density
        edge = np.max(np.abs(xyz[:, :2]), axis=1) >= self.half-1e-8
        spilled = ids[edge & (xyz[:, 2] > self.rim)]
        self.overflow_ml += self.volumes[spilled].sum()
        self.volumes[spilled] = 0.
        self.rasterize()

    def snapshot(self):
        return dict(**super().snapshot(), particle_relative_density=self.density[self.active])


class PBFBlood(FluidBlood):
    use_sph = 0


class SPHBlood(FluidBlood):
    use_sph = 1
