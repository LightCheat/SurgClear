# Surgical-RUA 手术台仿真

在 Surgical-RUA 根目录运行以下命令。默认显示手术台、仰卧训练假人和空的腹部方槽。只有传入 `--tissue` 时才会放入组织模型。

```bash
conda activate surgclear
python mujoco-sim/simulate.py
```

[查看本地演示图片和视频](demos/README.md) · 演示文件统一放在 `mujoco-sim/demos/`，按手术台、出血、吸引、烟雾、自动场景和 PiPER 双臂分类。

在工程根目录或 `mujoco-sim/` 运行时，`--preview` 只写文件名即可自动归类。原来直接写到 `mujoco-sim/` 下的路径也会自动归类。启用 `--piper` 时归入 `demos/piper/`。指定其他输出目录时，脚本按给定路径保存，自动创建缺少的目录，并打印保存位置。导出 MP4 请使用装有 `imageio-ffmpeg` 的 `surgclear` 环境。

手术台由头枕、抬高 13° 的背板、水平中段和左右腿板组成，配有侧轨、支柱和脚轮。当前姿态固定，不支持动态调节。

内置模型的 MJCF 描述和网格集中在 [`assets/`](assets/) 下。

| 模型 | 描述文件 | 网格及加载方式 |
| --- | --- | --- |
| 手术台 | [table.xml](assets/table.xml) | 直接读取同目录的 [rounded_panel.obj](assets/rounded_panel.obj)，可用 `--scene` 单独打开 |
| PiPER 机械臂 | [piper.xml](assets/piper.xml) | [双臂装配脚本](piper/__init__.py) 从 [piper-meshes.zip](assets/piper-meshes.zip) 读取网格，用 `--piper` 加载，无需解压 |

[训练假人](mannequin.py) 和 [腹腔内壁](lining.py) 在加载时动态生成。TissueLab 导出的组织模型与纹理仍放在原历史目录，通过 `--tissue` 指定。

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

- 只看空手术台可用 `python mujoco-sim/simulate.py --scene mujoco-sim/assets/table.xml`。
- 加上 `--preview mujoco-sim/demos/table/preview.png` 可以渲染一张图后退出。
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
  --seconds 6 --preview mujoco-sim/demos/bleeding/film.webp
python mujoco-sim/bleeding_particles.py --tissue "$job" --source 0 0 --rate 0.5 \
  --seconds 6 --preview mujoco-sim/demos/bleeding/particles.webp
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
| `--headless --seconds 8` | 无窗口运行。也可用 `--preview mujoco-sim/demos/suction/grid.webp` 生成动画或指定 PNG 生成最终帧 |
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

## 方案 3 与随机重置

在工程根目录运行。使用相同的组织、种子和参数，两个求解器会收到同一组出血条件。首次启动会调用本地 g++ 或 clang++，把 [C++17 求解器](fluid/solver.cpp) 编译到 `mujoco-sim/.local/fluid/`。后续按源码哈希复用，无需 GPU 或额外的 Python 包。没有激活 Conda 时可用 `./TissueLab/.venv/bin/python -E` 代替 `python`。

```bash
conda activate surgclear
job=TissueLab/asset/20261214_020106

# 对比同一组初始条件，省略 --seed 可在每次启动时随机
python mujoco-sim/suction_pbf.py --tissue "$job" --seed 40
python mujoco-sim/suction_sph.py --tissue "$job" --seed 40
```

| 入口 | 本地求解方法 |
| --- | --- |
| [PBF](suction_pbf.py) | 预测三维位置，按邻域密度进行 4 轮压缩约束投影，再重建速度并做 XSPH 平滑。内部步长最大 2 ms。参考 [Position Based Fluids](https://mmacklin.com/pbf_sig_preprint.pdf)。 |
| [SPH](suction_sph.py) | 弱可压缩 SPH。由密度和线性状态方程计算压力，使用对称压力项、黏性项和短距离稳定项推进。内部步长最大 0.5 ms。参考 [Particle-Based Fluid Simulation for Interactive Applications](https://matthias-research.github.io/pages/publications/sca03.pdf)。 |

两种实现共用三维邻域搜索、重力、表面接触、体积记录和吸引判定。MuJoCo 负责手术台、组织、吸引管和相机。求解器直接更新粒子位置和速度，连续液面用于显示和生成相机标签。渲染会把粒子体积投影回高度图，两个求解器的画面可能相近。碰撞和遮挡仍基于静态高度图，无法描述完全被上层组织遮住的空间。参数用于演示，未经血液实验标定。

### 每轮如何重置

- 两个新入口默认启用随机化。原来的 `suction_grid.py` 和 `suction_particles.py` 可加 `--randomize` 或 `--seed 40` 启用同一套规则。
- 启动时从上方投射 MuJoCo 射线，记录每个采样点最先命中的网格和高度。随机候选区须连续命中同一组织网格并满足局部高度差限制。排除底板、内壁、空隙和网格交界。新粒子从出血点附近半径 1.9 mm 内的真实命中位置产生，第一颗位于中心。找不到有效区域时会报错。
- 每轮在候选网格单元中随机选一个中心，峰值流量均匀抽取 0.12～0.22 mL/s，目标总量均匀抽取 0.38～0.65 mL。初始液量为零，前 1.6 s 采用平滑曲线从零增到峰值，默认前 0.5 s 最多约 0.0091 mL。达到总量后停止新增，已有液体继续流动。
- 自动演示默认在第 4 秒开启吸引，最大吸引流量 0.6 mL/s。自动吸口读取仿真内部的液量图来选目标。用 `--manual` 手动操作，方向键移动，`S` 开关吸引，`Enter` 开关出血。手动暂停出血后再开启，会重新缓慢起流，累计上限保留。
- 按 `Backspace` 清空液体、粒子、吸引状态、计时和奖励，切换下一轮种子。按 `R` 使用当前种子重新开始。两种重置都保留组织模型和相机。指定首轮种子后，第 k 轮种子为首轮种子加 k−1。

| 参数 | 用途 |
| --- | --- |
| `--source X Y` | 固定出血点，使用相对腹部中心的毫米坐标，程序从可见组织网格取得 Z |
| `--rate 0.15` / `--volume 0.5` | 分别固定峰值流量或本轮累计出血上限，其余未固定项继续随机 |
| `--ramp 2` | 调整渐增时间，单位秒 |
| `--continuous` | 取消总量上限，保留缓慢起流，与 `--volume` 互斥 |
| `--start 5` / `--stop 6` | 更改自动吸引开始时间或提前关闭出血的时间，单位秒 |
| `--episodes 3 --seconds 8` | 离线运行三轮，每轮 8 秒。WebP 顺序播放各轮，PNG 仅保存末轮最后一帧 |

### 采集与训练调用

```bash
# 连续采集三轮，含相机数据和逐步状态。只需统计时可把 --record 目录改成 --csv 新文件.csv
python mujoco-sim/suction_sph.py --tissue "$job" --seed 40 \
  --headless --episodes 3 --seconds 8 --record mujoco-sim/.local/records
```

随机模式的 `steps.csv` 每行附带 `episode`、`seed`、`source_geom`、出血点 XYZ、峰值、渐增时间、目标总量和本步平均流量。静态 `surface.npz` 保存 `tissue_geom_id`，负值表示没有命中组织。每帧单独保存本轮 `source_mm`、`source_geom_id` 和 `episode`。方案 3 还会保存粒子相对密度 `particle_relative_density`，它是最近一次求解时的核密度与参考密度之比。

以下 Python 代码从 `mujoco-sim` 目录运行。

```python
from suction_pbf import PBFScene

env = PBFScene("../TissueLab/asset/20261214_020106", seed=40, manual=True)
env.step(0.05)
print(env.metrics)
env.reset()          # 下一组位置、峰值和总量
env.reset(seed=40)   # 恢复指定种子的初始状态
env.command(0, 0, pump=True)
env.step(0.05)
print(env.metrics["suction_step_ml"], env.metrics["reward"])
```

运行 `python -m unittest discover -s mujoco-sim` 可从根目录检查两个求解器、出生点、渐增曲线、重置重播、守恒和原有功能。

## 烟雾和血液蒸汽

[交互演示](smoke_demo.py) 在同一组织上显示左侧虚拟电刀、右侧吸引管和烟雾。下方读数依次为接触及吸引状态、目标可见度、累计产烟、吸引清除、自然消散、场内剩余。

从工程根目录启动。Ubuntu 下可用现有 `surgclear` 环境，也可将 `python` 替换成 `./TissueLab/.venv/bin/python -E`。交互窗口需要 GLFW 和兼容模式 OpenGL 3.3，离线渲染使用 EGL。导出 MP4 还需要 `imageio-ffmpeg`，已在 `surgclear` 中验证。

```bash
conda activate surgclear
job=TissueLab/asset/20261214_020106
python mujoco-sim/smoke_demo.py --tissue "$job" --kind steam --seed 40
```

| 模式 | 烟源条件 |
| --- | --- |
| `--kind cut`，默认 | 刀尖沿组织表面移动，接触并加热时连续产烟 |
| `--kind coag` | 接触时脉冲式产烟，平均产烟量较低 |
| `--kind steam` | 自动开启液膜出血。刀尖停在出血点上，接触处液层厚度超过 0.025 mm 才产生蒸汽。蒸汽上升更快、寿命更短 |

自动演示在 0.4 秒接触，3.4 秒开启吸引并移向烟柱，6.4 秒停止加热并提起电刀。自动吸引根据接触点和气流定位，供观察效果和构造对照。它直接读取场景状态，未训练视觉策略。用 `--start 99` 可在 10 秒演示中关闭吸引。用 `--manual` 从接触加热、泵关闭的状态开始手动操作。

### 全景观察器械运动

从工程根目录运行以下命令，左侧自由相机显示手术台、假人和两件器械，右侧同步显示术野、末端轨迹和坐标。

```bash
python mujoco-sim/smoke_demo.py --global --tissue TissueLab/asset/20261214_020106 --kind cut --seed 40
```

橙色表示刀尖，青色表示吸口。XY 为俯视轨迹，XZ 为侧视轨迹。两张图都以本轮初始目标点为原点，每格 10 mm，保留最近 10 秒。空心圆为轨迹起点，实心圆为当前末端。坐标相对目标点，CSV 中的 XY 相对腹部开口中心，Z 是世界坐标高度。

默认模式下，两件器械是独立的 MuJoCo `mocap` 刚体。[运动脚本](smoke_simulator/scene.py) 和 [吸引管控制](suction_scene.py) 直接更新位置，保持朝向固定。启用 [松灵 PiPER 双臂](#松灵-piper-双臂) 后，器械刚性安装在腕部，由逆运动学求解关节位置。

- **电刀** 初始悬在目标上方 10 mm。切割和凝血时，水平偏移按 `x = 6 sin(1.18 t)`、`y = 3 sin(1.67 t)` 变化（mm，t 为秒）。向下投射射线获取组织高度，若无命中或相邻高度跳变达到 1 mm，保留上一个有效点。蒸汽模式固定水平位置并跟随液面。加热结束后抬起 18 mm。
- **吸引器** 默认从旁侧等待位出发。目标水平位置为接触点加上 0.55 秒的气流漂移量和固定偏移 `(4, -1) mm`。默认目标高度比接触点高 37 mm，沿目标方向每秒最多推进 115 mm，另外按地形修正安全间距。用 `--tip X Y` 可以锁定水平目标。

加上 `--no-hud` 可仅显示全景。加上 `--preview mujoco-sim/demos/smoke/global.mp4` 可导出视频。`--record` 保存主相机的原始 RGB 和深度，不含标注、近景或轨迹图。切换相机不会改变仿真时间步或器械控制。

| 操作 | 效果 |
| --- | --- |
| `S`、方向键、Page Up / Page Down | 开关吸引、水平移动、升降吸口，每次移动 4 mm。操作后由用户控制吸口，`A` 切换自动跟踪 |
| Enter、`U`、`I J K L` | 开关加热、提起 12 mm 或放下、沿组织移动电刀（水平每步 2 mm）。操作后由用户控制电刀，抬起时停止产烟 |
| `B` | 在开启血液的场景中切换出血 |
| `G`、Home | 切换全景和近景、恢复相机初始位置。全景下左键旋转、右键平移、滚轮缩放 |
| `V` | 切换术野俯视和斜视。全景模式下只更改右上角近景 |
| 空格、`R`、Backspace、Esc | 暂停或继续、重播本轮、换下一组随机参数、退出 |

省略 `--seed` 随机初始化。每轮从射线命中组织的连续表面选取位置，并随机化基准产烟速率和水平气流。保持种子和操作相同可重播。

- `--source X Y --fixed` 指定组织上的接触区并固定电刀。可重复添加 `--extra-source X Y` 作为同步加热的附加烟源。XY 相对腹部开口中心，单位 mm。
- `--blood` 让切割或凝血时同时出血。烟雾版使用网格液膜，电刀和吸口共享同一组织坐标。烟量、液量独立核算，蒸汽不会扣除液量。
- `--rate 1.2 --wind 6 2 --intensity 1.1` 分别指定基准产烟速率（U/s）、水平气流（mm/s）和光学厚度倍率。凝血、蒸汽和时间调制会改变瞬时速率。
- `--reach 68 --angle 54 --gap 37` 设置吸引范围（mm）、锥形半角（度）和自动吸口高度（mm）。`--start` 和 `--end` 分别指定自动吸引开始时间和加热结束时间（s）。

### 导出视频和训练数据

```bash
# 视频包含统计栏。用 --no-hud 隐藏，或用 .webp 导出动画、.png 导出末帧
python mujoco-sim/smoke_demo.py --tissue "$job" --kind steam --seed 40 \
  --preview mujoco-sim/demos/smoke/steam.mp4 --seconds 10

# 每轮包含初始帧，此后每秒 20 帧。省略 --headless 可以采集手动操作
python mujoco-sim/smoke_demo.py --tissue "$job" --kind cut --seed 40 \
  --headless --episodes 2 --seconds 5 --record mujoco-sim/.local/records
```

`--record` 在指定目录新建 `Smoke_时间戳` 子目录。只需要统计时，改用 `--headless --csv 新文件.csv`，跳过图形上下文和逐帧图像。训练接口也可直接调用，以下代码在 `mujoco-sim` 中运行。

```python
from smoke_simulator.scene import SmokeScene

env = SmokeScene("../TissueLab/asset/20261214_020106", seed=40, manual=True)
x, y, z = env.anchor
env.command_cautery(x, y, lift=0, powered=True)
env.command(x, y, z + 32, pump=True)
env.step(0.05)
print(env.metrics["smoke_removed_step_u"], env.metrics["visibility"], env.metrics["reward"])
particles = env.smoke.snapshot()
env.reset(seed=40)
```

- `steps.csv` 按 `episode`、`frame` 对齐时间、种子、工具状态、两套收支和奖励。每个活跃粒子代表 1/128 U 相对烟量。累计产烟等于吸除、自然消散和剩余量之和。只有进入捕获区的粒子计入 `smoke_removed_step_u`，消散单列在 `smoke_expired_step_u`。血液以 mL 计量。
- `surface.npz` 提供组织高度场、几何 ID、世界坐标偏移和吸引参数。逐帧 NPZ 保存无统计栏的 `rgb`、场景深度 `depth_m`、沿视线累加的光学厚度 `smoke_density`、不透明度 `smoke_alpha`、相机、器械、烟源、粒子和液膜状态。深度指向实体表面。粒子 XYZ 为 mm，XY 相对开口、Z 为世界高度。加上 `world_offset_mm` 后除以 1000 可转换为 MuJoCo 世界坐标（m）。
- `visibility` 是初始接触点周围半径 17 mm 圆盘上方的平均垂直透光率，范围 0 到 1。该指标与观察角度无关，忽略器械和噪声纹理。评估实际相机某一片区域时，使用该区域内 `1 - smoke_alpha` 的平均值。
- 默认单步 `reward` 为本步吸除量加上 0.6 倍可见度变化，再减去 0.5 倍的吸口接触标志乘步长（秒）。血液奖励单列为 `blood_reward`。可见度改善也可能来自漂移或消散，可用关闭吸引的同种子轨迹比较。

[三维粒子](smoke_simulator/particles.py) 受浮升、平滑扰动、气流、阻尼和锥形吸引影响。组织高度场阻挡吸引路径。粒子随时间扩大、淡出，由 [OpenGL 渲染器](smoke_simulator/renderer.py) 使用朝向相机的噪声软粒子绘制，逐像素与 MuJoCo 场景深度比较。U 是仿真相对量。模型未标定真实烟雾浓度、温度、蒸发量、负压或流场。

在有 EGL 的机器上，从工程根目录执行 `SMOKE_GL_TEST=1 python -m unittest discover -s mujoco-sim` 可额外验证前景遮挡与粒子光学厚度叠加。

## 自动化手术场景生成器

[场景入口](scenario_demo.py) 使用固定的 TissueLab 模型，按种子生成出血和电刀接触事件。[生成与校验](scenario_generator/generator.py)、[表面采样](scenario_generator/surface_sampler.py)、[调度](scenario_generator/event_scheduler.py)、[MuJoCo 接入](scenario_generator/scene.py) 和 [历史记录](scenario_generator/scenario_manager.py) 各自独立。沿用现有的网格液膜和三维烟雾求解器，未改动 PBF、SPH 或单独的烟雾演示。

### 启动编辑器

以下命令均在工程根目录运行。现有的 TissueLab 虚拟环境已装好 PyYAML。新环境在安装原工程依赖后，执行 `python -m pip install -r mujoco-sim/scenario_generator/requirements.txt`。窗口还需要 Tk、Pillow 和 EGL。无窗口批量仿真无需 Tk 和图形上下文。

```bash
py=./TissueLab/.venv/bin/python
job=TissueLab/asset/20261214_020106
"$py" -E mujoco-sim/scenario_demo.py --tissue "$job" --type mixed --difficulty hard --seed 40 --seconds 10
```

省略 `--tissue` 时选用本地最新的 TissueLab 时间戳目录中已导出的模型。使用 `--config` 时默认读取配置中记录的模型路径。

1. 在左侧选择场景、难度、分区、数量和作用组织。速率留空时随机采样。点「生成并保存」应用左侧参数，「换种子」会生成一组新参数。默认关闭自动吸引，勾选后重新生成即可观察吸除效果。
2. 红色 B 表示出血点，蓝色 S 表示电刀接触点。点右侧时间表的一行暂停并选中事件，再点组织移动位置。点击「编辑所选事件」修改起始时间、持续时间、速率、渐增时间、初始积血或电刀模式和相对功率。成功修改后保存新配置并回到零时刻。
3. 点「开始仿真」运行或暂停。按 F5 按当前配置重播。按 Backspace 或点「下一轮」使用下一个种子重新生成。重播手动调整过的场景请加载 YAML 或选择历史记录。
4. 底部历史列表可载入本地配置。用「另存 YAML」导出独立副本。换模型后须重新采样，几何指纹不匹配时程序拒绝套用旧坐标。

### 场景与难度

| 参数 | 作用 |
| --- | --- |
| `--type clean / blood / smoke / mixed` | 干净、出血、电刀烟雾或混合，默认 mixed |
| `--difficulty easy / medium / hard` | 每种启用的污染源分别为 1、1–2、2–3 个，同时调整强度、时间分布、组织选择和位置间距 |
| `--blood-count`、`--smoke-count` | 覆盖难度对应的数量，每种最多 3 个 |
| `--blood-organ`、`--smoke-organ` | 指定 geom 名，使用 `--list-organs` 查看编号、名称和可见格数。沿用导出模型的名称，不推断解剖分类 |
| `--blood-rate`、`--smoke-rate` | 分别指定出血峰值（mL/s）和标称烟量（U/s）。实际烟量还受相对功率、切割或凝血模式和时间调制影响 |
| `--seconds`、`--auto` | 每轮 4–600 秒，默认 15 秒。自动吸引示范优先跟随正在产烟的接触点，其他时间跟踪积血 |
| `--split training / validation / testing` | 分开存放，分区与用户种子共同派生独立随机序列。建议为正式实验再分配不重叠的种子范围 |
| `--level 1 / 2 / 3 / 4` | 课程预设依次为单源、同类多源、动态交替、困难混合。预设自行决定类型、难度和数量，不能同时指定这三类参数 |

### 批量生成和复现

```bash
# 查看组织名称
"$py" -E mujoco-sim/scenario_demo.py --tissue "$job" --list-organs

# 只校验并写出 20 份配置，每轮种子加一
"$py" -E mujoco-sim/scenario_demo.py --tissue "$job" --type mixed --difficulty medium \
  --split training --seed 1000 --episodes 20 --generate-only

# 按课程等级执行 3 轮，记录每步结果
"$py" -E mujoco-sim/scenario_demo.py --tissue "$job" --level 4 --auto --split validation \
  --seed 20000 --episodes 3 --headless

# 找到首轮配置并重播。去掉 --headless 即可在编辑器中打开
cfg=$(find mujoco-sim/scenario_dataset/training -path '*/scenario_1000_*/config.yaml' -print -quit)
"$py" -E mujoco-sim/scenario_demo.py --config "$cfg" --headless

# 从已装 imageio-ffmpeg 的 surgclear 环境导出对照视频，也支持 WebP 动画和 PNG 末帧
conda activate surgclear
python mujoco-sim/scenario_demo.py --tissue "$job" --seed 40 --difficulty hard --seconds 10 \
  --auto --preview mujoco-sim/demos/scenarios/auto-example.mp4
```

按配置内容生成场景 ID。默认目录为 `mujoco-sim/scenario_dataset/<分区>/<场景ID>/`，可用 `--dataset` 更改。配置、运行结果和视频默认仅在本机保存，Git 忽略这些输出。

- `config.yaml` 保存种子、物理随机序列种子、组织路径与几何指纹、采样后的全部事件及气流。
- `metadata.json` 包含模型的 geom 和 mesh 编号、名称、时间表和运行库版本。只生成配置时不会创建虚构的实验结果。
- `runs/<时间戳>/steps.csv` 记录初始状态和每 0.05 秒的指标，包括各出血点和各接触事件的累计产生量。`runs/<时间戳>/result.json` 保存本轮结果，场景目录的 `result.json` 保存最近一次结果。中途结束时 `complete` 为假。多次重播保留各次记录。
- `position` 是接触点世界坐标（m），`local_position` 是编译后网格局部坐标（m）。三角面按面积加权采样，结合重心坐标、朝向、可见网格及向下射线校验。`emission_position` 沿表面法向偏移 0.05 mm，供烟雾粒子使用。液膜只向命中同一组织的邻近网格注入。
- `initial_blood_volume` 在零时刻注入，计入液量总账。后续出血按渐增曲线启动。多个出血点可同时工作。单把虚拟电刀在切割和凝血接触间抬起并移动，两次接触至少相隔 0.12 秒。烟雾扩散和自然消散可以重叠。
- 同一配置可重建初始场景与事件。跨平台浮点或渲染结果可能有微小差异。该工具不保存任意时刻的物理状态快照。电刀移动、吸引和相对功率均为仿真近似。

### Python 调用

在 `mujoco-sim` 下可直接创建并重置环境。只调用场景类时不写磁盘，按需使用 `Dataset`。

```python
from scenario_generator.generator import Options
from scenario_generator.scene import ScenarioScene
from scenario_generator.scenario_manager import Dataset

scene = ScenarioScene("../TissueLab/asset/20261214_020106", seed=40,
                      options=Options(kind="mixed", difficulty="hard", seconds=10))
db = Dataset()
db.begin(scene)
try:
    while scene.elapsed < scene.duration:
        scene.step(0.05)
        db.log.save(scene)
finally:
    db.finish(scene)
config = scene.config
scene.reset()               # 下一组种子
scene.reset(config=config)  # 精确重建已保存的事件
```

## 松灵 PiPER 双臂

在工程根目录运行。模型和网格均已包含在 [assets](assets/) 目录，来源与许可见 [PiPER 模型说明](piper/README.md)。运行时不需要 ROS、网络或真实机械臂。

```bash
py=./TissueLab/.venv/bin/python
job=TissueLab/asset/20261214_020106

# 空夹爪，查看手术台、两台机械臂与固定立柱
"$py" -E mujoco-sim/simulate.py --piper

# 左臂持电刀、右臂持吸引器，使用已有出血和烟雾演示
"$py" -E mujoco-sim/smoke_demo.py --piper --seed 40 --blood --tissue "$job"

# 运行多事件场景，点击「双臂 / 术野」切换相机
"$py" -E mujoco-sim/scenario_demo.py --piper --type mixed --difficulty hard \
  --seconds 10 --seed 40 --auto --tissue "$job"
```

在 `smoke_demo.py` 里按 `1` 查看手术台全景、`2` 查看双腕和器械、`3` 查看立柱背面。也可以在启动时传入 `--arm-view 1`、`2` 或 `3`。按 `G` 在双臂与术野之间切换。左键旋转，右键平移，滚轮缩放。原来的吸引器和电刀按键继续有效。`--piper` 模式下可省略 `--tissue`，默认加载最近导出的 TissueLab 模型。

两根 80 × 80 mm 槽型立柱固定在手术台远侧，配有底板、锚栓、顶部安装板。以开口中心在地面的投影为原点，X 正方向朝假人足部，Y 正方向朝立柱，Z 向上。两根立柱中心距为 960 mm。安装面高度按两件器械的握持位置和吸口弯头分别选取。

| 机械臂 | 安装面中心 XYZ（m） | 器械 | MuJoCo 关节名 |
| --- | --- | --- | --- |
| 左臂 | (-0.48, 0.38, 0.96) | 电刀 | `left_joint1` 至 `left_joint6` |
| 右臂 | (0.48, 0.38, 0.90) | 吸引器 | `right_joint1` 至 `right_joint6` |

空夹爪模式可以用原生 MuJoCo 控制器查看关节运动。Python 中用 `load_table(tissue, piper=True)` 生成模型，通过 `mj_resetDataKeyframe(model, data, model.key("piper_home").id)` 恢复预设姿态。持械模式用 `SmokeScene(..., piper=True)` 或 `ScenarioScene(..., piper=True)`。仅改变机器人选项即可复用已有组织配置。重播历史配置时仍需在命令行加 `--piper`。

持械演示把两件器械作为各自腕部的固定子刚体，沿用原任务的目标位置和固定朝向。每次更新使用雅可比矩阵和阻尼最小二乘逆解，在关节限位内更新关节位置及控制目标。手动指定不可达点时保留原姿态。CSV 中 `left_j1_rad` 到 `right_j6_rad` 为两臂转角，`left_error_mm` 和 `right_error_mm` 为实际末端和目标间的距离，`piper_contacts` 为该帧 MuJoCo 场景接触数。烟雾采集的 NPZ 还包含 `piper_qpos`、`piper_ctrl` 和正运动学计算出的真实仿真器械位姿。

该模式用于观察关节运动及验证几何布局。立柱固定于世界坐标，未做结构或锚固强度计算。器械为刚性安装，没有求解夹持滑移、接触力、轨迹避障和实机速度限制。接触计数仅覆盖启用碰撞的几何体，不能据此判断实机安全性。
