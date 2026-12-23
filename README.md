# Surgical-RUA

Surgical-RUA 是一个在本机运行的手术影像建模与三维展示工程。可以从同一场景的照片和视频生成带颜色、纹理的 Blender 模型，再将 TissueLab 的建模结果转换为 MuJoCo 场景，放入手术台上训练假人的腹部。

| 想做什么 | 从哪里开始 | 主要输出 |
| --- | --- | --- |
| 根据多张画面构建分层组织、褶皱和血管，导出 MuJoCo 场景 | [TissueLab](TissueLab/README.md) · [打开网页](http://127.0.0.1:8744/) | Blender 工程、渲染图、MuJoCo 场景与模型包 |
| 对齐多视角影像、补充遮挡区域、手动勾画组织和修正表面 | [Model Studio](model-studio/intake/README.md) · [打开网页](http://127.0.0.1:4173/) | Blender 工程、GLB、纹理、选区掩膜和相对深度图 |
| 在手术台上查看训练假人、腹部开口和已导出的组织 | [MuJoCo 手术台](mujoco-sim/README.md) · [启动脚本](mujoco-sim/simulate.py) | 交互式三维窗口或 PNG 预览图 |
| 比较组织表面出血、流动和低处积血 | [液膜演示](mujoco-sim/bleeding.py) · [刚体粒子演示](mujoco-sim/bleeding_particles.py) | 交互窗口、WebP 动画或 PNG 单帧 |
| 对比两种连续液面的吸引效果并采集数据 | [网格液量场](mujoco-sim/suction_grid.py) · [虚拟粒子](mujoco-sim/suction_particles.py) | 吸引量、奖励、RGB、深度、掩码与液量图 |
| 随机重置出血环境，对比方案 3 的两种三维粒子求解器 | [PBF](mujoco-sim/suction_pbf.py) · [SPH](mujoco-sim/suction_sph.py) | 缓慢起流、吸引交互、可复现的多轮轨迹 |
| 模拟电刀烟雾和血液蒸汽，练习清除遮挡 | [烟雾演示](mujoco-sim/smoke_demo.py) · [参数和采集](mujoco-sim/README.md#烟雾和血液蒸汽) | 三维粒子、吸除量、术野可见度、RGB、深度与烟雾遮罩 |
| 自动生成、编辑和复现多点出血及电刀烟雾 | [场景生成器](mujoco-sim/scenario_demo.py) · [使用说明](mujoco-sim/README.md#自动化手术场景生成器) | YAML 配置、事件时间表、批量数据集与逐步运行记录 |
| 查看固定立柱与松灵 PiPER 双臂持械运动 | [双臂模型](mujoco-sim/piper/) · [启动与控制](mujoco-sim/README.md#松灵-piper-双臂) | 双臂全景、腕部近景、立柱背面与关节轨迹 |

两个网页工作台独立运行，各自管理登录和历史记录。**要把组织放进假人腹部，请从 TissueLab 开始。** 当前转换功能读取 TissueLab 生成的 Blender 工程。

> 仅供研究和可视化展示。模型的尺寸、深度、背面和遮挡区域可能来自估算，不能用于临床诊断、测量或手术规划。手术台、假人和组织使用静态几何。演示通过位置判断器械接触，未求解接触力或软组织形变。

## 快速开始

以下命令在 Ubuntu 的 Surgical-RUA 工程根目录执行。推荐先用内置示例跑通流程，无需登录或使用 ChatGPT 额度。

### 1. 启动 TissueLab

本机需安装 Blender，已验证 Blender 4.5 LTS。首次启动会联网配置独立的 Python 3.12 环境和 MuJoCo 3.8.1 等依赖。安装脚本需要 `uv` 或 Ubuntu 的 `python3-pip`。

```bash
./TissueLab/start.sh
```

打开 [http://127.0.0.1:8744/](http://127.0.0.1:8744/)，保留启动终端。可用 `./TissueLab/setup.sh` 单独安装或检查依赖。Windows 启动入口见 [TissueLab 说明](TissueLab/README.md)。

### 2. 从示例生成模型并保存

1. 选择 **快速** 精度，点击 **运行本地示例**。Blender 在后台生成工程。网页可切换主视角、侧视角、白模和交互式 3D 预览。
2. 在结果下方点击 **转换为 MuJoCo**。转换器将组织顶点色烘焙为 PNG 贴图，将血管曲线转成网格，按场景单位换算成米，再用 MuJoCo 加载验证。
3. 点击 **保存**，然后点击 **打开文件夹**，记下本次任务的时间戳目录。也可从 **历史记录 → 查看结果** 打开已有工程进行转换。
4. 点击 **在 MuJoCo 中打开** 可单独查看组织。要同时显示手术台和假人，在另一个终端执行下一步。

### 3. 放入假人腹部

将示例时间戳 `20261214_020106` 换成上一步生成的目录名。以下命令复用 TissueLab 的 Python 环境。已激活配置好 MuJoCo 的 `surgclear` Conda 环境时，也可用 `python` 替换 `./TissueLab/.venv/bin/python -E`。

```bash
# 不传路径，显示手术台、仰卧假人和空的腹部方槽
./TissueLab/.venv/bin/python -E mujoco-sim/simulate.py

# 加载本次建模结果，从全景观察
job=TissueLab/asset/20261214_020106
./TissueLab/.venv/bin/python -E mujoco-sim/simulate.py --tissue "$job"

# 从上方近距离查看腹部
./TissueLab/.venv/bin/python -E mujoco-sim/simulate.py --tissue "$job" --abdomen
```

`--tissue` 接受时间戳目录、其下的 `mujoco/` 目录、`scene.xml`、MuJoCo 导出 ZIP 或包含 MuJoCo 的保存包。ZIP 可直接读取。单独复制 XML 时需一并保留 `meshes/` 和 `textures/`。

- **摆放与尺寸**　组织和血管整体居中，最低点贴合槽底。方槽边长取水平包围盒的长边加 4 mm，深度取模型高度加 2 mm。开口最大为 208 × 208 mm，深度上限为 164 mm。超出时仅等比例缩小本次显示，终端会打印比例，原文件保持不变。
- **腹腔内壁**　加载模型时自动沿组织外轮廓生成四面弧形内壁，从边缘贴图或材质取色，与组织形成视觉衔接。未加载时保留空槽。
- **观察视角**　按 `]` 切换到腹部相机，按 `Esc` 回到自由相机。鼠标左键拖动旋转，右键拖动平移，`Shift` 加右键拖动可在水平面内平移。右键双击组织可重设视角中心，滚轮缩放。
- **其他场景**　加上 `--preview mujoco-sim/demos/table/preview.png` 可渲染图片后退出。用 `--scene mujoco-sim/assets/table.xml` 可单独查看手术台。`--scene` 与 `--tissue`、`--abdomen` 互斥。

### 4. 对比两种出血演示

沿用上一步的组织目录，分别在终端中运行。

```bash
job=TissueLab/asset/20261214_020106
./TissueLab/.venv/bin/python -E mujoco-sim/bleeding.py --tissue "$job"
./TissueLab/.venv/bin/python -E mujoco-sim/bleeding_particles.py --tissue "$job"
```

两个脚本默认从腹部相机观察同一出血点。按 `Enter` 开关出血，空格暂停或继续，`Backspace` 重置。方案 1 用带颜色的动态液膜显示流动和积血，方案 2 用 MuJoCo 刚体球模拟重力、碰撞和堆积。出血点、流量、粒子数量和预览导出方式见 [出血演示说明](mujoco-sim/README.md#组织表面出血演示)。

### 5. 尝试吸引并采集数据

```bash
job=TissueLab/asset/20261214_020106
./TissueLab/.venv/bin/python -E mujoco-sim/suction_grid.py --tissue "$job"
./TissueLab/.venv/bin/python -E mujoco-sim/suction_particles.py --tissue "$job"
```

两个入口都显示连续的血液表面。默认自动追踪积血，按方向键手动移动吸口，按 `S` 开关吸引，按 `Backspace` 重播。用 `--headless --record mujoco-sim/.local/records` 采集 8 秒的带标签数据。实际移除量单独记录在 `suction_step_ml`。参见 [吸引演示和数据采集](mujoco-sim/README.md#吸引演示和数据采集)。

### 6. 对比 PBF 和 SPH 并随机重置

```bash
job=TissueLab/asset/20261214_020106
./TissueLab/.venv/bin/python -E mujoco-sim/suction_pbf.py --tissue "$job" --seed 40
./TissueLab/.venv/bin/python -E mujoco-sim/suction_sph.py --tissue "$job" --seed 40
```

首次运行需要支持 C++17 的 g++ 或 clang++。不传种子时自动随机。用相同种子对比两个求解器时，出血位置、峰值流量和目标总量相同。按 `Backspace` 更换随机环境，按 `R` 重播本轮。详细参数见 [方案 3 与随机重置](mujoco-sim/README.md#方案-3-与随机重置)。

### 7. 观察血液蒸汽和烟雾吸引

```bash
./TissueLab/.venv/bin/python -E mujoco-sim/smoke_demo.py \
  --tissue TissueLab/asset/20261214_020106 --kind steam --seed 40
```

默认演示先产烟，第 3.4 秒开启吸引，第 6.4 秒停止加热。将 `steam` 改为 `cut` 或 `coag` 观察切割或凝血烟雾。按 `R` 重播，按 `V` 在斜视和俯视之间切换。完整操作、导出视频和训练接口见 [烟雾和血液蒸汽](mujoco-sim/README.md#烟雾和血液蒸汽)。

按 `G` 或在启动时加上 `--global`，可以在手术台全景旁同步观察术野、刀尖和吸口的运动轨迹。详见 [全景观察器械运动](mujoco-sim/README.md#全景观察器械运动)。

### 8. 生成和复现手术场景

```bash
./TissueLab/.venv/bin/python -E mujoco-sim/scenario_demo.py \
  --tissue TissueLab/asset/20261214_020106 --type mixed --difficulty hard --seconds 10 --seed 40
```

点击「开始仿真」观察多点出血和多次电刀接触。点击右侧时间表中的某个事件，再点击组织可以移动位置。按 F5 重播，按 Backspace 换下一轮。配置和结果保存在 `mujoco-sim/scenario_dataset/`。新环境还需安装 [场景生成器依赖](mujoco-sim/scenario_generator/requirements.txt)。详见 [批量生成、课程等级和历史记录](mujoco-sim/README.md#自动化手术场景生成器)。

### 9. 查看松灵 PiPER 双臂

```bash
./TissueLab/.venv/bin/python -E mujoco-sim/smoke_demo.py --piper --seed 40 --blood
```

默认加载最近导出的 TissueLab 组织。按 `1` 看全景、`2` 看夹爪、`3` 看铝型材立柱。左臂持电刀，右臂持吸引器。想单独检查安装位置，可执行 `./TissueLab/.venv/bin/python -E mujoco-sim/simulate.py --piper`。更多用法见 [松灵 PiPER 双臂](mujoco-sim/README.md#松灵-piper-双臂)。

## 使用自己的影像

### TissueLab 组织建模

1. 点击 **Continue with ChatGPT**，在 OpenAI 官方页面登录并授权。网页按账号实际返回的选项列出视觉模型和推理强度。
2. 导入同一视野的图片或视频，最多 8 个文件，合计不超过 250 MB。视频在本机分段抽帧。点击缩略图指定主视角，最多勾选 8 张画面，可裁去底部界面。
3. 设置主视野宽度、网格精度、表面血管和建模要求。默认保留层间空隙，可勾选 **填补层间空隙** 生成独立补形。补形可能与原网格交叠。
4. 选择建模方式，检查发送内容并确认。可查看任务进度、取消任务、查看服务返回的 Token 消耗，或从历史记录复用素材。

| 建模方式 | 工作过程 | 可调整的提示词 |
| --- | --- | --- |
| 参数建模 | 根据选中画面规划组织体块、沟槽、褶皱和血管，可开启试渲染校正 | [planner.txt](TissueLab/planner.txt) |
| 直接建模 | 生成受限的数学曲面代码，对照试渲染结果修形，可下载 `geometry.txt` | [direct_prompt.txt](TissueLab/direct_prompt.txt) |

网页 3D 预览使用简化网格。完整材质、独立组织和血管曲线可在 Blender 工程中查看。MuJoCo 保留颜色和贴图，光泽、程序凹凸和次表面散射与 Blender 渲染会有差异。

### Model Studio 多视角表面重建

该工作台需要 Node.js 24.5 或更高版本及 npm。新环境先安装 Python 3、venv、pip 和 curl，再运行重建安装脚本下载依赖和模型权重。已有环境可直接执行启动命令。

```bash
./model-studio/reconstruction/setup.sh
./model-studio/intake/start.sh
```

打开 [http://127.0.0.1:4173/](http://127.0.0.1:4173/)。离线体验可选择 **示例影像 → 本地规则 → 生成组织模型**。

- **导入与选区**　一次最多 20 个文件，单个最多 500 MB，合计最多 1 GB。支持图片和视频混选、历史素材复用、暂停视频勾画组织，以及自动排除部分器械、黑边和界面元素。
- **多视角融合**　以主画面为基准，在本机对齐其他视角，用可靠的对应区域补充遮挡纹理并融合相对深度。点击 **查看来源** 可检查各画面的贡献。所有视角都不可见的区域可能留空。
- **规划与修正**　可使用本地规则、ChatGPT 视觉分析或文字规划。支持自动启动 Blender 窗口或后台建模。生成后可对照三视图调整造型、请求视觉复核、保留和比较修订版本。
- **自定义智能体**　参阅 [智能体说明](model-studio/agent/README.md)、[分层提示词](model-studio/agent/prompts/)和[工作流配置](model-studio/agent/workflows/surface.json)。算法和示例见[表面重建说明](model-studio/reconstruction/README.md)。

## 文件保存在哪里

MuJoCo 内置的 [手术台](mujoco-sim/assets/table.xml) 和 [PiPER 机械臂](mujoco-sim/assets/piper.xml) 模型描述及配套网格统一存放在 [`mujoco-sim/assets/`](mujoco-sim/assets/)。TissueLab 导出的组织模型保留在各自的历史目录中。

MuJoCo 的演示图片、WebP 动画和 MP4 视频按功能存放在 [`mujoco-sim/demos/`](mujoco-sim/demos/README.md)。在工程根目录或 `mujoco-sim/` 中运行时，给 `--preview` 传文件名即可自动归类。例如 `python mujoco-sim/simulate.py --piper --preview arms.png` 会生成 `mujoco-sim/demos/piper/arms.png`。演示媒体仅保存在本机，训练数据和场景记录仍使用各自的输出目录。

TissueLab 每次建模建立独立目录。以下为已完成转换和保存的典型结构。

```text
TissueLab/asset/<时间戳>/
├── images/                     原始图片及候选帧
├── videos/                     原始视频
├── history.json                任务设置、状态与用量记录
├── <主图名>_<时间戳>.blend     可编辑的 Blender 工程
├── plan.json                   建模方案
├── mujoco/
│   ├── scene.xml               MuJoCo 场景入口
│   ├── meshes/                 组织和血管网格
│   ├── textures/               颜色贴图
│   ├── manifest.json            对象、材质和尺寸清单
│   └── TissueLab_MuJoCo.zip     独立 MuJoCo 场景包
└── TissueLab_<时间戳>_models.zip
```

**保存** 会把 Blender 工程和已转换的 MuJoCo 场景打包到同一条历史记录下。先保存再转换时，请再次点击 **保存** 更新模型包。重复保存不新增历史记录，复用素材重新建模会创建新目录。

Model Studio 的原始素材按生成批次归档到 `model-studio/assets/<日期>/<时间与编号>/`。项目和模型版本位于 `model-studio/intake/.local/projects/`，包括 `tissue.blend`、`tissue.glb`、贴图、掩膜和检查结果。暂存区位于 `model-studio/intake/.local/staged/`。

## 本地数据与连接

- 两个网页服务均供本机单用户使用，请用 `127.0.0.1` 访问，避免将端口转发到公网。登录通过官方授权页面完成，无需在本项目中填写 ChatGPT 密码。
- 导入前请去除患者姓名、病历号、画面叠字、文件名和元数据中的身份信息。使用视觉分析或复核时，确认后会向 OpenAI 发送选定画面和相关文字，可能消耗账号额度。原始视频和音频留在本机。
- 模型包不包含原始图片和视频，但贴图、模型、预览图及对象名称仍可能包含敏感信息。退出账号不会删除本地文件。请勿提交或公开分享素材、历史目录、凭据及未经检查的导出结果。

## 常见问题与验证

| 问题 | 处理方式 |
| --- | --- |
| 默认端口被占用 | TissueLab 可用 `TISSUELAB_PORT=8745 ./TissueLab/start.sh`。Model Studio 可用 `PORT=0 ./model-studio/intake/start.sh`，按终端显示的地址访问。 |
| 找不到 Blender | TissueLab 用 `BLENDER_EXE`，Model Studio 用 `SURGICAL_RUA_BLENDER`，也兼容旧变量 `SURGCLEAR_BLENDER`。将对应环境变量设为 Blender 可执行文件的绝对路径后重启服务。 |
| 加载模型包时找不到场景 | 在 TissueLab 中完成 **转换为 MuJoCo** 并重新保存。仅含 Blender 工程的 ZIP 无法放入假人。 |
| 转换或建模失败 | 检查 TissueLab 任务目录内的 `mujoco.log` 或 `engine.log`，并核对 Blender 路径、目录权限和磁盘空间。 |

安装对应模块的依赖后，可从根目录运行以下检查。

```bash
# TissueLab 测试，包含真实 Blender 渲染和 MuJoCo 转换，使用模拟的账号接口
BLENDER_TEST=1 ./TissueLab/.venv/bin/python -E -m pytest TissueLab/tests -q

# 假人、出血、吸引、液量守恒和奖励
./TissueLab/.venv/bin/python -E -m unittest discover -s mujoco-sim

# Model Studio 多视角融合与网页服务测试
./model-studio/reconstruction/.runtime/bin/python -E model-studio/reconstruction/verify_fusion.py
npm --prefix model-studio/intake test
```
