"""MuJoCo opaque pass + instanced OpenGL smoke, using metric depth for soft intersections."""
import ctypes
import os
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates


def configure_gl(headless):
    """Select the platform before either MuJoCo or PyOpenGL imports GL symbols."""
    os.environ['MUJOCO_GL'] = 'egl' if headless else 'glfw'
    if sys.platform.startswith('linux') and 'OpenGL.GL' not in sys.modules:
        os.environ['PYOPENGL_PLATFORM'] = 'egl' if headless else 'glx'
        # Use the same GL dispatch library as MuJoCo in mixed Conda/system installs.
        from OpenGL import platform
        platform.PLATFORM.GL = ctypes.CDLL('libGL.so.1')
        from OpenGL import GL  # bind symbols before EGL imports the wrappers


def _noise():
    rng = np.random.default_rng(237)
    grid = np.indices((256, 256))/256
    image = np.zeros((256, 256))
    for octave in range(6):
        side = 4 << octave
        image += .57**octave*map_coordinates(rng.normal(size=(side, side)),
                                              grid*side, mode='grid-wrap', order=3)
    return np.clip(.5+.22*(image-image.mean())/image.std(), 0, 1).astype('f')


def project(camera, points, width, height):
    """Eye depth in metres and viewport coordinates measured from bottom left."""
    p = points-camera.pos
    right = np.cross(camera.forward, camera.up)
    z = p @ camera.forward
    pixels = height*camera.frustum_near/(camera.frustum_top-camera.frustum_bottom)
    scale = pixels/np.maximum(z, 1e-6)
    x = width*.5+(p @ right)*scale
    y = height*.5+(p @ camera.up)*scale
    return np.column_stack((x, y, z)), scale


class Billboards:
    """Add optical depths into a float texture. This sum is independent of draw order."""

    def __init__(self, width, height):
        from OpenGL import GL as gl
        from OpenGL.GL.shaders import compileProgram, compileShader
        self.w, self.h = width, height
        if not gl.glGetString(gl.GL_VERSION):
            raise RuntimeError('当前进程没有可用的 OpenGL 上下文。请从 smoke_demo.py 启动。')
        root = Path(__file__).parent
        self.program = compileProgram(
            compileShader((root/'smoke.vert').read_text(), gl.GL_VERTEX_SHADER),
            compileShader((root/'smoke.frag').read_text(), gl.GL_FRAGMENT_SHADER))
        self.vao = gl.glGenVertexArrays(1)
        self.buffer = gl.glGenBuffers(1)
        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.buffer)
        for i in range(2):
            gl.glEnableVertexAttribArray(i)
            gl.glVertexAttribPointer(i, 4, gl.GL_FLOAT, False, 32, ctypes.c_void_p(16*i))
            gl.glVertexAttribDivisor(i, 1)
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        self.noise, self.depth, self.target = gl.glGenTextures(3)
        for tex in (self.noise, self.depth, self.target):
            gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
            noise = tex == self.noise
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R32F, 256 if noise else width,
                            256 if noise else height, 0, gl.GL_RED, gl.GL_FLOAT,
                            _noise() if noise else None)
            for flag in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
                gl.glTexParameteri(gl.GL_TEXTURE_2D, flag, gl.GL_LINEAR)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        self.fbo = gl.glGenFramebuffers(1)
        previous = gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D,
                                  self.target, 0)
        if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError('无法创建用于烟雾的浮点帧缓冲。')
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous)
        gl.glUseProgram(self.program)
        gl.glUniform1i(gl.glGetUniformLocation(self.program, 'noiseTex'), 0)
        gl.glUniform1i(gl.glGetUniformLocation(self.program, 'depthTex'), 1)
        gl.glUniform2f(gl.glGetUniformLocation(self.program, 'viewport'), width, height)
        gl.glUseProgram(0)

    def draw(self, sprites, depth):
        from OpenGL import GL as gl
        tau = np.zeros((self.h, self.w), np.float32)
        if not len(sprites):
            return tau
        previous = gl.glGetIntegerv(gl.GL_FRAMEBUFFER_BINDING)
        gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.fbo)
        try:
            gl.glDrawBuffer(gl.GL_COLOR_ATTACHMENT0)
            gl.glReadBuffer(gl.GL_COLOR_ATTACHMENT0)
            gl.glViewport(0, 0, self.w, self.h)
            for cap in (gl.GL_DEPTH_TEST, gl.GL_CULL_FACE, gl.GL_SCISSOR_TEST, gl.GL_ALPHA_TEST):
                gl.glDisable(cap)
            gl.glClearColor(0., 0., 0., 0.)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendEquation(gl.GL_FUNC_ADD)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.noise)
            gl.glActiveTexture(gl.GL_TEXTURE1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self.depth)
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, self.w, self.h, gl.GL_RED, gl.GL_FLOAT,
                               np.ascontiguousarray(depth, dtype=np.float32))
            gl.glUseProgram(self.program)
            gl.glBindVertexArray(self.vao)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.buffer)
            data = np.ascontiguousarray(sprites, dtype=np.float32)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data, gl.GL_STREAM_DRAW)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, len(data))
            gl.glReadPixels(0, 0, self.w, self.h, gl.GL_RED, gl.GL_FLOAT, tau)
        finally:
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
            gl.glBindVertexArray(0)
            gl.glUseProgram(0)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, previous)
            gl.glPopAttrib()
        return tau

    def close(self):
        from OpenGL import GL as gl
        gl.glDeleteProgram(self.program)
        gl.glDeleteTextures([self.noise, self.depth, self.target])
        gl.glDeleteFramebuffers(1, [self.fbo])
        gl.glDeleteBuffers(1, [self.buffer])
        gl.glDeleteVertexArrays(1, [self.vao])


class Camera:
    """Used by the same GLFW window, EGL previews and recorded observations."""

    def __init__(self, scene, width, height, overhead=False):
        import mujoco as mj
        self.width, self.height = width, height
        self.viewport = mj.MjrRect(0, 0, width, height)
        self.view = mj.MjvScene(scene.model, maxgeom=3000)
        self.camera = mj.MjvCamera()
        self.wide = mj.MjvCamera()
        self.option = mj.MjvOption()
        self.ctx = mj.MjrContext(scene.model, mj.mjtFontScale.mjFONTSCALE_150)
        self.ctx.readDepthMap = mj.mjtDepthMap.mjDEPTH_ZEROFAR
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        self.billboards = Billboards(width, height)
        self.reset(scene, overhead)

    def reset(self, scene, overhead=False):
        self.home(scene)
        self.set_detail(scene, overhead)

    def home(self, scene):
        """Independent free camera framing the wheels, table, patient and tools."""
        import mujoco as mj
        mj.mjv_defaultFreeCamera(scene.model, self.wide)
        self.wide.azimuth, self.wide.elevation = 110., -37.
        self.wide.distance = 2.55
        self.wide.lookat[:] = [0., 0., .59]
        if scene.piper:
            from piper import viewpoint
            viewpoint(self.wide, scene.arm_view, self.width/self.height)

    def set_detail(self, scene, overhead):
        import mujoco as mj
        self.overhead = overhead
        mj.mjv_defaultFreeCamera(scene.model, self.camera)
        if overhead:
            self.camera.type = mj.mjtCamera.mjCAMERA_FIXED
            self.camera.fixedcamid = scene.model.camera('abdomen').id
        else:
            self.camera.azimuth, self.camera.elevation = 90., -51.
            self.camera.distance = .205
            self.camera.lookat[:] = (scene.anchor+scene.origin+[0.,0.,21.])/1000

    def observe(self, s, *, wide=False, upload=True):
        import mujoco as mj
        w, h = self.width, self.height
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.ctx)
        if s.with_blood and upload:
            s.update_mesh()
            mj.mjr_uploadMesh(s.model, self.ctx, s.mesh_id)
            mj.mjr_uploadTexture(s.model, self.ctx, s.texture_id)
        mj.mjv_updateScene(s.model, s.data, self.option, None, self.wide if wide else self.camera,
                           mj.mjtCatBit.mjCAT_ALL, self.view)
        mj.mjr_render(self.viewport, self.view, self.ctx)
        rgb = np.empty((h,w,3), np.uint8)
        z = np.empty((h,w), np.float32)
        mj.mjr_readPixels(rgb, z, self.viewport, self.ctx)
        camera = self.eye = mj.mjv_averageCamera(*self.view.camera)
        near, far = camera.frustum_near, camera.frustum_far
        depth = (near*far)/(near+z*(far-near))
        smoke = s.smoke
        xyz, scale = project(camera, (smoke.xyz+s.origin)*.001, w, h)
        size = smoke.size*scale*.001
        sprites = np.c_[xyz, size, smoke.optical_depth, smoke.rotation,
                        (smoke.ids*.61803)%1., (smoke.ids*.41421)%1.]
        visible = (xyz[:, 2] > near) & (xyz[:, 2] < far)
        tau = self.billboards.draw(sprites[visible], depth)
        alpha = -np.expm1(-tau)
        # Composite the same neutral scattering colour for all emitters.
        cover = alpha > 1e-5
        color = np.array([224., 229., 232.], np.float32)
        pixels = rgb[cover]
        rgb[cover] = pixels+(color-pixels)*alpha[cover,None]
        return dict(rgb=rgb[::-1].copy(), depth_m=depth[::-1].copy(),
                    camera_world_m=camera.pos.copy(), camera_forward=camera.forward.copy(),
                    camera_up=camera.up.copy(), focal_px=h*near/(camera.frustum_top-camera.frustum_bottom),
                    smoke_density=tau[::-1].copy(), smoke_alpha=alpha[::-1].copy())

    def close(self):
        self.billboards.close()
        self.ctx.free()
