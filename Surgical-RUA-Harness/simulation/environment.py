"""Read-only integration with the sibling simulator. No changes to its sources."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parent / "mujoco-sim"


def tissue_path(path=None):
    if path is not None:
        return Path(path).expanduser().resolve()
    scenes = sorted((ROOT.parent / "TissueLab/asset").glob("*/mujoco/scene.xml"))
    if not scenes:
        raise FileNotFoundError("未找到 TissueLab 组织模型，请使用 --tissue 指定 XML、目录或 ZIP")
    return scenes[-1]


def load_table(tissue=None):
    if str(SIM) not in sys.path:
        sys.path.insert(0, str(SIM))
    import mujoco as mj
    from simulate import load_table as build

    model = build(tissue_path(tissue))
    return model, mj.MjData(model)


def make_scenario(path=None, seed=40, *, difficulty="hard", kind="blood", seconds=5.0, piper=False):
    if str(SIM) not in sys.path:
        sys.path.insert(0, str(SIM))
    from scenario_generator.generator import Options
    from scenario_generator.scene import ScenarioScene

    scene_type = ScenarioScene
    if piper:
        # Loaded after adding the sibling simulator's Python modules to sys.path.
        from .piper_scene import PiperScene

        scene_type = PiperScene
    return scene_type(
        tissue_path(path),
        seed=seed,
        piper=piper,
        options=Options(kind=kind, difficulty=difficulty, seconds=seconds),
    )


def film_camera(scene, width=640, height=480, *, camera_id="abdomen", tint=None):
    """Same dynamic mesh/texture upload as bleeding_demo.render_frame, without HUD."""
    import mujoco as mj
    import numpy as np

    from blood_perception.camera_interface import CameraInterface

    def upload(renderer):
        if scene.mesh_id is None:
            return
        scene.update_mesh()
        if renderer._gl_context is not None:
            renderer._gl_context.make_current()
        mj.mjr_uploadMesh(scene.model, renderer._mjr_context, scene.mesh_id)
        if scene.texture_id is not None:
            if tint is not None:
                scene.texture[:] = np.clip(scene.texture * tint, 0, 255)
            mj.mjr_uploadTexture(scene.model, renderer._mjr_context, scene.texture_id)

    return CameraInterface(scene.model, scene.data, camera_id, width, height, prepare=upload)
