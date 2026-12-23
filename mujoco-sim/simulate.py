"""启动带训练假人的手术台仿真。用 --tissue 加载 TissueLab 的场景、目录或模型包。"""

import argparse
import os
import time
import zipfile
from pathlib import Path


TABLE = Path(__file__).resolve().parent / "assets" / "table.xml"


def preview_path(path: Path, group: str) -> Path:
    """Keep demo exports out of the source directory and respect custom folders."""
    root = Path(__file__).resolve().parent
    parent = path.parent.resolve()
    if parent == root or (path.parent == Path(".") and parent == root.parent):
        path = root / "demos" / group / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def tissue_spec(path):
    import mujoco

    path = path.expanduser().resolve()
    if path.is_dir():
        # 既接受导出目录，也接受上一层时间戳目录。
        if (path / "mujoco/scene.xml").is_file():
            path /= "mujoco"
        path /= "scene.xml"
    if not path.is_file():
        raise ValueError(f"找不到 TissueLab 场景或模型包：{path}")
    if path.suffix.lower() != ".zip":
        return mujoco.MjSpec.from_file(str(path))

    # 两种导出包的根目录不同。只读取场景所需资源，不解压到磁盘。
    with zipfile.ZipFile(path) as package:
        names = package.namelist()
        prefix = "mujoco/" if "mujoco/scene.xml" in names else ""
        if prefix + "scene.xml" not in names:
            raise ValueError("压缩包中没有 scene.xml，请先在 TissueLab 中转换为 MuJoCo。")
        assets = {
            name.removeprefix(prefix): package.read(name)
            for name in names
            if name.startswith((prefix + "meshes/", prefix + "textures/"))
            and name.endswith((".msh", ".png"))
        }
        xml = package.read(prefix + "scene.xml").decode("utf-8")
        return mujoco.MjSpec.from_string(xml, assets=assets)


def tissue_bounds(model):
    """取组织和血管整体的空间包围盒，单位为米。"""
    import mujoco
    import numpy as np

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    root = model.body("tissuelab").id
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for i in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[i]] != root:
            continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        # 编译后各网格的原点和朝向不同，先还原到同一坐标系。
        world = vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
        low = np.minimum(low, world.min(axis=0))
        high = np.maximum(high, world.max(axis=0))
    if not np.isfinite(low).all():
        raise ValueError("TissueLab 场景中未找到组织网格。")
    return low, high


def table_spec(tissue=None):
    import mujoco
    from mannequin import Mannequin, insert_dimensions

    table = mujoco.MjSpec.from_file(str(TABLE))
    table.stat.center = [0, 0, .58]
    table.visual.global_.azimuth = 114
    table.visual.global_.elevation = -40
    table.lights[0].diffuse = [.46, .44, .42]
    scene = tissue_spec(tissue) if tissue is not None else None
    size = None
    insert = None
    if scene is not None:
        body = scene.body("tissuelab")
        if body is None:
            raise ValueError("未找到 tissuelab 主体，请指定 TissueLab 导出的 MuJoCo 模型。")
        insert = scene.compile()
        low, high = tissue_bounds(insert)
        size = high - low

    side, floor, scale = insert_dimensions(size)
    lining = None
    if insert is not None:
        from lining import contact_ring
        lining = contact_ring(insert, low, high, scale)
        del insert
    Mannequin(table, side, floor, lining)
    if scene is not None:
        # TissueLab stores all tissue and vessel meshes directly on this body.
        if scale < 1:
            for mesh in scene.meshes:
                mesh.scale[:] *= scale
            for geom in body.geoms:
                geom.pos[:] *= scale
            print(f"组织超出假人腹部容量，本次仅显示为原尺寸的 {scale:.1%}。原文件保持不变。")
        center = (low + high) / 2
        center[2] = low[2]
        body.pos[:] = (body.pos - center) * scale
        table.site("abdomen_floor").attach_body(body, prefix="")
        table.assets.update(scene.assets)
        print(f"假人腹部开口 {side:.1f} × {side:.1f} mm，组织已放入。")
    return table


def load_table(tissue=None, *, piper=False):
    spec = table_spec(tissue)
    if piper:
        from piper import add_pair
        add_pair(spec)
        spec.stat.center = [0., .095, .70]
        spec.visual.global_.azimuth = 92.
        spec.visual.global_.elevation = -21.
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description="Surgical-RUA 手术台仿真")
    parser.add_argument("--preview", type=Path, metavar="PNG", help="保存预览图后退出")
    parser.add_argument("--abdomen", action="store_true", help="从上方近距离查看假人腹部")
    parser.add_argument("--piper", action="store_true", help="安装双 PiPER 机械臂与固定铝型材立柱")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--tissue", type=Path, metavar="PATH",
                       help="在训练假人腹部加载 TissueLab 的 scene.xml、导出目录、历史目录或 ZIP")
    scene.add_argument("--scene", type=Path, help="单独加载指定 MJCF 场景，不添加手术台")
    args = parser.parse_args()

    if args.scene and args.piper:
        parser.error("--piper 仅适用于手术台场景。")
    if args.scene and args.abdomen:
        parser.error("--abdomen 仅适用于手术台假人场景。")

    # 必须在导入 MuJoCo 前选择渲染后端。
    os.environ["MUJOCO_GL"] = "egl" if args.preview else "glfw"
    import mujoco

    try:
        model = (mujoco.MjModel.from_xml_path(str(args.scene.expanduser()))
                 if args.scene else load_table(args.tissue, piper=args.piper))
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    if args.abdomen:
        # A table-sized shadow map casts blocky shadows at this magnification.
        model.light_castshadow[:] = 0
        model.vis.headlight.diffuse[:] = [.20, .20, .20]
    data = mujoco.MjData(model)
    if args.piper:
        mujoco.mj_resetDataKeyframe(model, data, model.key("piper_home").id)
    mujoco.mj_forward(model, data)

    if args.preview:
        from PIL import Image

        path = preview_path(args.preview, "piper" if args.piper else "table")
        with mujoco.Renderer(model, height=800, width=1280) as renderer:
            renderer.update_scene(data, camera="abdomen" if args.abdomen else -1)
            Image.fromarray(renderer.render()).save(path)
        print(f"已保存 {path}")
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)
        if args.abdomen:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera("abdomen").id
        # 在每次刷新之间推进约 1/60 秒的仿真。
        steps = max(1, round(1 / (60 * model.opt.timestep)))
        while viewer.is_running():
            start = time.monotonic()
            mujoco.mj_step(model, data, nstep=steps)
            viewer.sync()
            remaining = steps * model.opt.timestep - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
