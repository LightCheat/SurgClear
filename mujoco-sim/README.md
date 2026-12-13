# SurgClear 手术台仿真

在 SurgClear 根目录运行以下命令。默认显示手术台、仰卧训练假人和空的腹部方槽。只有传入 `--tissue` 时才会放入组织模型。

```bash
conda activate surgclear
python mujoco-sim/simulate.py
```

手术台由头枕、抬高 13° 的背板、水平中段和左右腿板组成，配有侧轨、支柱和脚轮。当前姿态固定，不支持动态调节。请将 `mannequin.py`、`table.xml` 和 `assets/rounded_panel.obj` 保持在原来的相对位置。

将示例时间戳替换为实际的 TissueLab 历史目录名。

```bash
python mujoco-sim/simulate.py --tissue TissueLab/asset/20261214_020106/mujoco/scene.xml
```

`--tissue` 也可指向包含 `scene.xml` 的目录、上一层时间戳目录、导出的 MuJoCo ZIP 或包含 MuJoCo 的模型保存包。ZIP 可直接读取。使用 XML 时请保留旁边的 `meshes/` 和 `textures/`。

### 腹部近景

```bash
python mujoco-sim/simulate.py --tissue TissueLab/asset/20261214_020106 --abdomen
```

按 `Esc` 切回自由相机，按 `]` 切到腹部相机。自由相机下可以双击鼠标右键定位到组织，用滚轮缩放，左键拖动旋转。

脚本会把组织和血管一起居中放到槽底，保留朝向、颜色和贴图。方槽边长取模型水平包围盒的长边加 4 毫米，深度取高度加 2 毫米。开口中心与手术台的 `table_center` 水平对齐，`abdomen_floor` 标记槽底中心。

加载组织后，[lining.py](lining.py) 从方槽四周向模型投射射线，沿检测到的外轮廓生成弧形内壁。内壁取色自组织边缘的贴图，缺少可用贴图时使用材质颜色或默认组织色。内壁在边缘略微搭接，槽底用相近的颜色填充。空槽保留原有深色内衬。

内壁只在加载时生成，提供视觉衔接，不改写导出网格，也没有物理缝合、受力或碰撞约束。特殊凹形或互不相连的组织可能出现局部覆盖。可用 `--abdomen` 检查，也可用 `--scene` 单独对照原组织场景。

本训练假人的开口上限为 208 毫米，深度上限为 164 毫米。可容纳的模型按原尺寸显示。超过容量时，程序会在本次显示中等比例缩小模型并在终端输出比例，原文件保持不变。假人与组织用于静态展示，未启用接触或变形。

- 只看空手术台可用 `python mujoco-sim/simulate.py --scene mujoco-sim/table.xml`。
- 加上 `--preview preview.png` 可以渲染一张图后退出。
- `--scene 路径` 用于单独查看一个 MJCF 场景，不能和 `--tissue` 同时使用。
- 如果没有激活 Conda 环境，也可以将命令中的 `python` 换成 `./TissueLab/.venv/bin/python -E`。
