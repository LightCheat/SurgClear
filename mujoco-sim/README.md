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

## 组织表面出血演示

两个独立入口都需要 `--tissue`，支持的路径与上文相同。请在工程根目录运行，先关闭一个窗口再启动另一个，或分别在两个终端运行。

```bash
conda activate surgclear
job=TissueLab/asset/20261214_020106

# 方案 1，观察液膜覆盖、分流和积血
python mujoco-sim/bleeding.py --tissue "$job"

# 方案 2，观察粒子下滑、碰撞和堆积
python mujoco-sim/bleeding_particles.py --tissue "$job"
```

窗口默认使用腹部相机。按 `Enter` 停止或重新开启出血，停止后已有液体会继续流动。空格暂停或继续整个仿真。`Backspace` 清空液体并重置出血和时钟。`Esc` 切到自由视角，`]` 回到腹部相机。终端在切换状态和退出时显示统计量。

| 参数 | 用法 |
| --- | --- |
| `--source X Y` | 以开口中心为原点的毫米坐标。腹部相机中向右为 +X，向上为 +Y。默认选最高的可见组织点，终端打印实际采样坐标。指定点落在组织外会提示错误。 |
| `--rate 0.85` | 每秒注入的模拟体积，单位 mL/s。默认值供演示使用。 |
| `--overview` | 从手术台全景开始。 |
| `--preview 文件名` | 无窗口导出。用 `.webp` 保存动画，用 `.png` 保存结束时刻的一帧。 |
| `--seconds 6` | 离线预览的仿真秒数，默认 6。 |
| `--radius 1.35` | 仅方案 2，刚体球半径，单位 mm，可选 0.5 至 1.5。 |
| `--count 1000` | 仅方案 2，预分配粒子数，可选 1 至 5000。全部释放后停止新增，保留运动和碰撞。 |

例如在同一位置以相同流量导出两段动画。使用其他模型时可省略 `--source`，让两个脚本自动选择同一个点。

```bash
python mujoco-sim/bleeding.py --tissue "$job" --source 0 0 --rate 0.5 \
  --seconds 6 --preview mujoco-sim/film.webp
python mujoco-sim/bleeding_particles.py --tissue "$job" --source 0 0 --rate 0.5 \
  --seconds 6 --preview mujoco-sim/particles.webp
```

### 模型原理和边界

两个脚本均在加载时从正上方向组织、内壁和槽底采样，生成静态高度图。可以表现可见的凹陷和沟槽，无法进入上层组织遮住的空间。陡峭边界可能有少量锯齿或局部穿插。原始组织文件、贴图和普通手术台入口保持不变。

- **方案 1**　[液膜计算模块](blood_flow.py) 在 181 × 181 网格上按相邻液面高度差转移体积。流到开口外沿并高于边缘的量记作溢出。动态网格随液层厚度更新高度和贴图坐标，浅层和血池颜色不同。残留颜色会淡出，不重复计算体积。终端显示累计出血、场内液量和溢出量。
- **方案 2**　[粒子脚本](bleeding_particles.py) 用 61 × 61 的高度场、底板和四壁进行碰撞。球体质量按球体积和 1060 kg/m³ 的演示密度计算。每累积一个球的体积就唤醒一个自由刚体，重力、法向接触和速度阻尼决定运动。流量相同的情况下，半径越小，粒子释放越快。默认 1000 个粒子约可供血 12.1 秒。粒子较多时窗口会慢于实时，可减小流量或缩短预览时长。
- **适用范围**　两者用于研究流程和相机画面验证，参数未经实验标定。这两个出血入口未加入吸引器。带吸引器的独立入口见下节。

用 `python -m unittest discover -s mujoco-sim` 运行测试。测试使用合成组织，不需要本地历史数据。

## 吸引演示和数据采集

两种状态都通过动态 UV 贴图和有高度的曲面网格显示。液膜单独使用一套俯视 UV，保留原模型的纹理和颜色。虚拟粒子不会在画面中显示为小球。

```bash
conda activate surgclear
job=TissueLab/asset/20261214_020106
python mujoco-sim/suction_grid.py --tissue "$job"
python mujoco-sim/suction_particles.py --tissue "$job"
```

- [网格版](suction_grid.py) 在 181 × 181 个单元中储存液柱的垂直高度。每格体积等于水平投影面积乘以液柱高度。邻居之间按液面高差转移体积，吸引时直接扣减单元液量。
- [虚拟粒子版](suction_particles.py) 用 NumPy 数组维护位置、速度、体积和活跃状态。粒子沿局部液面坡度移动，越过落差时受重力作用。按每个粒子的三维位置扣减体积，扣完释放槽位。双线性分配和高斯平滑得到连续液量图。统计吸引量只使用粒子实际减少的体积。

默认在第 2 秒开启吸引，第 4 秒关闭出血，之后继续清除积血。橙色灯带表示待机，青色表示吸引开启。自动演示直接读取液量分布来选目标，适合验证效果与采集示例。实际训练时应区分相机观察和仿真真值。

### 操作和参数

| 按键 | 作用 |
| --- | --- |
| 方向键 | 每次移动吸口 4 mm，同时接管为手动模式 |
| PageUp / PageDown | 抬高或降低吸口，调整自动跟随液面的间距 |
| S / A | S 手动开关吸引，A 切换自动和手动 |
| Enter / 空格 | Enter 开关出血，空格暂停或继续 |
| Backspace | 重置仿真，恢复启动参数。采集时进入新的 episode |
| Esc / ] | 切换自由视角或腹部相机 |

共用 `--source X Y`、`--rate`、`--overview` 和 `--preview`。下列选项仅适用于吸引演示。

| 参数 | 说明 |
| --- | --- |
| `--manual` | 初始由键盘控制，持续出血，吸引关闭 |
| `--tip X Y` | 固定吸口水平位置，单位 mm。相对腹腔中心，向右为 +X，向上为 +Y |
| `--gap 1.5` | 吸口到局部液面的跟随间距，单位 mm |
| `--radius 14` | 有效吸引半径，单位 mm。此处控制吸口范围 |
| `--flow 3.5` | 最大吸引流量，单位 mL/s |
| `--start 2 --stop 4` | 自动演示开启吸引、停止出血的时间，单位 s。用 `--continuous` 持续出血 |
| `--headless --seconds 8` | 无窗口运行。也可用 `--preview 文件.webp` 生成动画或指定 PNG 生成最终帧 |
| `--no-hud` | 隐藏窗口和预览统计。采集的图像始终不带统计文字 |
| `--csv 文件.csv` | 仅写逐步统计，文件必须是新文件。可同时使用 `--preview` |
| `--record 目录` | 在指定目录中新建带时间戳的子目录，保存逐步统计、图像和标签。与 `--csv` 二选一 |

### 采集和读取

```bash
# 用现有模型试验固定吸口，同时出血、吸引。降低吸引流量便于观察两者之差
python mujoco-sim/suction_grid.py --tissue "$job" --source 0 0 --tip 0 0 \
  --start 1 --continuous --rate 0.85 --flow 0.3 --headless --csv mujoco-sim/.local/trial.csv

# 自动采集 8 秒。省略 --headless 并加上 --manual 可以录制人工操作
python mujoco-sim/suction_particles.py --tissue "$job" --headless --seconds 8 \
  --record mujoco-sim/.local/records
```

默认控制周期为 0.05 s，每个动作期间以不超过 0.01 s 的子步推进液体。记录包括初始帧。8 秒共 161 帧。按 CSV 的 `frame` 对齐同名六位编号 NPZ，按 `episode` 分开重置前后的轨迹。交互录制固定使用启动时选定的相机，不跟随窗口旋转。

- `steps.csv` 包含仿真时间、吸口位置和位移、自动或手动状态、两个开关、每步出血量和吸引量、累计量、剩余量、溢出量、守恒误差、接触标记和奖励。
- `surface.npz` 保存静态表面位置、法向量、面积、出血点、吸口半径和流量参数。位置的 X、Y 相对腹部中心，Z 是世界高度，单位均为 mm。加上 `world_offset_mm` 后除以 1000 即为 MuJoCo 世界坐标，单位 m。
- `000000.npz` 等逐帧数据包含 `rgb`、`depth_m`、`blood_mask`、`volume_ml`、`height_mm`、`tip_world_m` 和 `time_s`。掩码来自相机分割，反映遮挡后的可见液面。液量图包含被吸管挡住的液体，两种图的坐标系和分辨率不同。虚拟粒子版额外保存活跃槽位、位置、速度和剩余体积。槽位可复用。

```python
import csv
from pathlib import Path
import numpy as np

run = max(Path("mujoco-sim/.local/records").glob("VirtualScene_*"))
with (run / "steps.csv").open() as fp:
    row = list(csv.DictReader(fp))[-1]
with np.load(run / f"{int(row['frame']):06d}.npz") as frame:
    print(frame["rgb"].shape, frame["blood_mask"].sum())
    print(frame["volume_ml"].sum(), row["remaining_ml"])
```

### 奖励和控制接口

吸口朝下。候选液体必须落在吸引范围内、位于吸口下方或包围吸口，且到吸口的连线未被采样的组织表面阻挡。对候选项按 `max(0, 1 - 距离 / 半径)` 加权分配本步流量，单项不超过自身液量。小单元被吸干后，剩余额度重新分配给其他候选项，所有候选项共用一个流量上限。

奖励使用 `suction_step_ml`。例如 0.05 s 内又流入 0.04 mL、实际吸走 0.01 mL，剩余量增加 0.03 mL，这一步仍获得 0.01 的吸引奖励，再扣除其他代价。全程应满足 `累计出血量 = 累计吸引量 + 剩余量 + 溢出量`。

[奖励实现](suction_scene.py) 取 1 mL 为参考体积。默认每步奖励等于实际吸引量减去三项代价。

- 剩余液量对时间的积分乘以 0.05。
- 本步吸口中心碰到或进入组织时扣除 0.5 乘以步长秒数。
- 将本步吸口位移除以步长得到平均速度，以 100 mm/s 归一化后取模长平方，乘以步长和 0.002。

以下示例在 `mujoco-sim` 目录中运行，无需渲染。换成 `from suction_particles import VirtualScene` 即可用同样的接口控制虚拟粒子版。

```python
from suction_grid import GridScene

scene = GridScene("../TissueLab/asset/20261214_020106", manual=True)
scene.reset()
x, y = scene.film.source_xy
scene.command(x, y, pump=False)
scene.step(1.0)
scene.command(x, y, pump=True)  # 可传 z 指定世界高度，省略时跟随液面
scene.step(0.05)
print(scene.metrics["suction_step_ml"], scene.metrics["reward"])
print(scene.film.snapshot()["volume_ml"].sum())
```

**适用边界**　当前吸管由运动学位姿驱动，接触代价来自吸口中心与高度图的相交检测。没有机械臂关节、整根吸管的接触力或组织形变。两种方案均基于从上方可见的静态表面，无法表示完全遮挡的多层空腔。血液是简化的体积与运动模型，流量、奖励系数和阻尼为演示参数，未经临床或实物标定。
