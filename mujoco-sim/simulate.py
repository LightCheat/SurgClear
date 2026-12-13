"""启动 SurgClear 桌面仿真。使用 --preview 导出图片。"""

import argparse
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="SurgClear 桌面仿真")
    parser.add_argument("--preview", type=Path, metavar="PNG", help="保存预览图后退出")
    args = parser.parse_args()

    # 必须在导入 MuJoCo 前选择渲染后端。
    os.environ["MUJOCO_GL"] = "egl" if args.preview else "glfw"
    import mujoco

    scene = Path(__file__).resolve().with_name("table.xml")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if args.preview:
        from PIL import Image

        with mujoco.Renderer(model, height=800, width=1280) as renderer:
            renderer.update_scene(data)
            Image.fromarray(renderer.render()).save(args.preview)
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)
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
