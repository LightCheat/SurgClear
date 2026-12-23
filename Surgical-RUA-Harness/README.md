# Surgical-RUA-Harness

本子工程支持 RGB-D 血液感知、右侧 PiPER 运动与吸引、闭环规则专家、轨迹采集和回放。默认保留 3 个视觉工具，绑定仿真控制器后共 14 个原子工具。所有控制仅用于 MuJoCo 仿真。

[双视角吸引演示](outputs/control/control.mp4) · [吸引前后对照](outputs/control/comparison.png) · [执行反馈](outputs/control/feedback.json)

[对照视频](outputs/demo/demo.mp4) · [末帧预览](outputs/demo/preview.png) · [目标与坐标](outputs/demo/targets.json) · [测试报告](outputs/evaluate/test_metrics.json) · [逐帧结果](outputs/evaluate/test_frames.json)

## Phase 12.4.3　四模型离线决策评估

[交互式报告](outputs/offline/v0_02/report.html) · [评估结论](PHASE12_4_3.md) · [空间误差追溯](outputs/offline/v0_02/spatial.md) · [视觉干预](outputs/offline/v0_02/vision.md) · [运行与断点恢复](training/offline/README.md)

已在相同的 2,242 个验证窗口上完成原始 Qwen3-VL-8B-Instruct 和三个轮末适配器的离线评估。候选模型为 Epoch 2。训练时按损失保存的 Best 仍为 Epoch 1。以上结果基于专家历史，尚未开展微调模型的 MuJoCo 闭环测试。

## Phase 12.4.1–12.4.2　QLoRA 试训练与 SFT-V0

[训练报告](PHASE12_4.md) · [训练脚本说明](training/sft/RUN_V0.md) · [25 组抽查](outputs/training/baseline_01/sft_v0/examples/comparison.html)

## Phase 12-R　新视觉专家与 SFT v2

[开发与验收报告](PHASE12_R.md) · [查看五类真实训练样本](outputs/sft_v2/examples.html) · [划分清单](sft_dataset/sft_v2/split_manifest.json) · [数据校验](outputs/sft_v2/validation.json)

本版本使用独立的 `expert_dataset/expert_v2/`、`sft_dataset/sft_v2/` 与 `outputs/sft_v2/`。运行 `python -m training.phase12r.validate` 复查数据，运行 `python -m training.phase12r.run` 按阶段续采和重建。两个命令均不训练模型。下方 Phase 12.1–12.3 入口仍对应旧版数据。

## Phase 12.1–12.3　SFT 数据与训练环境

[数据来源、使用命令和检查结果](PHASE12.md) · [数据分布](sft_dataset/dataset_report.json) · [标签校验](outputs/sft/validation.json) · [显存与梯度](outputs/sft/probe.json)

该阶段生成了 4,348 个训练决策和 1,026 个验证决策，按场景隔离。RTX 3090 已完成一次临时双图 QLoRA 检查，适配器已恢复初值。正式训练另用上方的 sft_v2。使用 `python main.py sft-validate` 可以复查旧数据，不更新任何权重。

## Phase 11 零样本 RUA

[使用说明](PHASE11.md) · [交互式对比报告](outputs/zero_shot/local_100/index.html) · [成功示例](outputs/zero_shot/demo/episode_000030.mp4) · [误报完成示例](outputs/zero_shot/demo/episode_000004.mp4)

在 100 个相同静态场景中，视觉专家、Oracle 专家和本地 Qwen3-VL-8B-Instruct Q4_K_M 分别成功 79、85 和 3 次。模型 48 次宣称完成中有 45 次未达标。真实远程 API 本轮未运行。所有模型轨迹均已完成工具和物理回放核验。

```bash
conda activate surgclear
cd Surgical-RUA-Harness
xdg-open outputs/zero_shot/local_100/index.html
python main.py rua --backend local --seed 12025 --video
```

## Phase 9–10 规则专家与轨迹采集

[完整使用说明](EXPERT.md) · [交互式复查](outputs/collection/index.html) · [统计报告](outputs/collection/report.md) · [视觉专家视频](outputs/expert/visual.mp4) · [Oracle 视频](outputs/expert/oracle_12025_weighted_score_multi.mp4)

100 个静态积血场景均已保存。视觉专家平均实际清除率 90.15%，79 个回合达到体积与撤离标准，46 个回合通过示范筛选。控制器的安全保护在 4 个回合中终止了执行。[全部回放](outputs/collection/replay_checks.json) 已核对 13,342 次调用和 651 帧 RGB-D。原始工具记录、独立仿真评价和训练导出分别存放。

```bash
conda activate surgclear
cd Surgical-RUA-Harness
xdg-open outputs/collection/index.html
python main.py expert --seed 12025 --video
python main.py replay expert_dataset/episode_000026 --video
```

## Phase 7–8 运动、吸引和反馈

从工程根目录运行单次验证。默认读取最近一份组织模型，下面的命令固定了本机验证所用的组织和种子。

```bash
conda activate surgclear
cd Surgical-RUA-Harness
python main.py control --tissue ../TissueLab/asset/20261214_020106 --seed 12 --video
xdg-open outputs/control/control.mp4
```

[演示脚本](control_demo.py) 在仿真第 3.5 秒采集一帧。它取 U-Net 最大可见区域的三维点，沿估计法向偏移 6 mm，先在初始高度横移，再下探。泵以 80% 强度运行 1.1 秒，随后关闭、上撤、回到初始位置并复查。选点只使用视觉工具的结果。固定动作序列用于验证接口，不会自动挑选下一个目标或重试。换种子或组织后，目标可能不可达，或因路径碰到组织而被拒绝。可用 `--output outputs/control_new` 保存其他试验。

左侧视频显示机械臂，右侧显示同一时刻的腹腔画面。末尾的绿色边界来自 U-Net。省略 `--video` 也会生成对照图和 JSON，包含观测摘要、定位结果、控制参数和每次反馈。

| 本机单次验证 | 结果 |
| --- | --- |
| 实际从仿真液膜中扣除的体积 | 0.1157 mL |
| 吸引前、复查时的可见血液像素 | 1,800 → 988 |
| 下探结束时实测 TCP 与指令目标的距离 | 0.119 mm |
| 轨迹最小保护间隙 / TCP 峰值线速度 | 4.32 mm / 67.54 mm/s |
| 结束状态 | 泵已关闭，已撤离，画面仍有血液 |

TCP 跟踪误差仅衡量运动执行。分割、三维重建、表面法向误差和血液在运动期间的流动都会影响实际吸引效果。出血和流动在动作期间持续更新，图像面积变化不能直接换算成吸走量。

### 在工具调用中启用控制

```python
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from blood_perception.segmentation.inference import BloodSegmenter
from simulation.control import PiperController
from simulation.environment import film_camera
from surgical_rua_harness import SurgicalRUAHarness

robot = PiperController(seed=12, difficulty="easy", seconds=13)
with film_camera(robot.scene) as camera:
    segmenter = BloodSegmenter("checkpoints/blood_unet.pt")
    tools = SurgicalRUAHarness(camera.capture, segmenter, controller=robot)
    schemas = list(tools.registry.values())
    print(tools.call("get_robot_state"))
    result = tools.call("move_relative", delta_m=[0, 0, -0.005], speed_m_s=0.03)
    if result["ok"]:
        obs = tools.observe_scene()
        print(tools.detect_blood(obs["frame_id"])["regions"])
    print(tools.retreat())
```

工具同步执行。向外部调用方只提供 `tools.call` 和 `tools.registry`。注册表由 [工具定义](surgical_rua_harness/tool_registry.py) 中的 `TOOLS` 和 `CONTROL_TOOLS` 合并为 `ALL_TOOLS`。控制响应可直接序列化为 JSON，不提供出血点、剩余血量或仿真掩码。宿主可调用 `robot.reset(seed=12)` 重置时钟、机械臂、泵和累计量，重置不向智能体开放。

| 控制工具 | 输入和反馈 |
| --- | --- |
| `get_robot_state()` | 左右臂 6 个关节的名称、角度、角速度和限位，右臂 TCP、工作空间、泵、碰撞以及剩余仿真时间 |
| `get_tcp_pose()` | 读取 `suction_tip` 的世界坐标 `position_m` 和单位四元数 `quaternion_wxyz`，吸口朝局部 −Z |
| `move_to_pose(position_m, quaternion_wxyz=None, speed_m_s=0.055)` | 世界系直线运动，省略姿态时保持当前方向。指定姿态时沿最短转角插值 |
| `move_relative(delta_m, speed_m_s=0.055)` | 以当前实测 TCP 为起点，沿世界系平移并保持方向 |
| `set_suction(enabled)` | 布尔开关，切换本身不消耗仿真时间 |
| `set_suction_level(level)` | 额定流量比例 0 到 1。零强度立即关泵，调高后仍要主动开启 |
| `wait(duration_s)` | 保持关节目标并推进仿真。至少 0.002 s，按最近的物理步取整 |
| `get_suction_state()` | 开关、强度、作用半径、流量上限、最近一次运动或等待的吸走量及累计量 |
| `check_motion_status()` | 返回最近一次运动、等待或撤离的结果，包括已拒绝的动作 |
| `check_collision()` | 当前接触对、保守间隙及 `unsafe`。查询成功的 `ok` 与是否安全分开判断 |
| `retreat(speed_m_s=0.055)` | 先关泵，保持 XY 和朝向，沿世界 +Z 撤到至少初始高度。若路径不可行则报告失败，泵保持关闭 |

- 运动结果包括 `ok`、`code`、`timestamp`、`elapsed_s`、实测 TCP、峰值速度、最小间隙、`removed_ml`、`mean_flow_ml_s` 及 `total_removed_ml`。有目标位姿时同时返回 `position_error_m` 与 `angle_error_rad`。
- 失败时查看 `failure_stage`。参数和初态检查为 `validation`，轨迹预检为 `preflight`，动态执行为 `execution`。例如 `workspace_limit`、`ik_unreachable`、`clearance_limit`、`speed_limit`、`tracking_error` 和 `episode_limit`。预检拒绝不移动、不扣时间。执行中遇到越界会丢弃该物理步、停在最后通过检查的状态，已完成的动作仍计入时间与吸走量。控制器拒绝运动或等待、回合结束时会关泵。
- 由一个调用方串行操作同一场景，只通过控制器推进时间。原演示的 `scene.step()` 会重设关节，在控制场景中已禁用。运动、等待、泵开关改变或重置后，须重新 `observe_scene()` 再检测和定位。帧号始终递增。

### 执行与限制

[控制适配层](simulation/control.py) 让左臂电刀停靠，右臂驱动吸引管。初始化后由位置执行器和速度前馈驱动关节，MuJoCo 每 2 ms 积分。仅在当前控制场景内使用 implicitfast、调整右臂伺服增益并将右臂六轴的关节干摩擦损失设为零。没有修改同级仿真源码或 MJCF。

[轨迹和碰撞检查](simulation/piper_motion.py) 用独立的 MuJoCo 状态做阻尼雅可比逆解，按平滑速度曲线逐点预检，执行时每个物理步再检查实际运动。TCP 速度可设为 2–80 mm/s，角速度上限 0.8 rad/s，关节速度上限 1.2 rad/s，吸口相对竖直方向最大倾角 12°。工作空间按组织开口动态计算。除 MuJoCo 接触外，按管口和管身几何采样，检查静态组织高度场、腹腔边缘及电刀，保留 1 mm 的仿真保护间隙。此近似不包括软组织形变和真实硬件安全验证。

[液膜适配](simulation/piper_scene.py) 复用原场景的出血时序、液膜流动和遮挡检查。最多每 10 ms 按实测 TCP 更新吸引，保留原向下半球范围并排除吸口背后的液体。当前半径 14 mm，满档流量上限 0.6 mL/s，实际扣除量取决于可达血量。支持 `blood` 和 `clean` 场景。

[控制回归测试](tests/test_control.py) 覆盖真实关节跟踪、路径中途的组织隆起、超速停机、吸口方向、遮挡、液量守恒、旧帧失效和基于本地 U-Net 的单次复查。几何测试固定了上述组织，缺少本地组织或权重时相关测试会跳过。

```bash
MUJOCO_GL=egl OMP_NUM_THREADS=4 python -m unittest discover -s tests -v
```

## 查看视觉感知效果

在 Surgical-RUA 根目录运行。本机 `surgclear` 环境已包含依赖。演示默认选取最近的 TissueLab 导出记录。可以加 `--tissue ../TissueLab/asset/20261214_020106` 指定历史目录，也可传 MJCF、导出目录或 ZIP。

```bash
conda activate surgclear
cd Surgical-RUA-Harness
python main.py demo --viewer
```

Viewer 的蓝绿色球是三维代表点，黄色箭头是法向。按空格暂停，R 重播，N 切换种子，Esc 切换到自由视角。默认播放 5 秒后停在末帧，仍可旋转观察。切换查看视角不会改变感知相机。标记仅加入显示场景，不参与物理碰撞，也不进入下一帧的感知输入。

```bash
# 以下命令均在本子工程内执行
python main.py camera
python main.py demo --seed 40 --video
python main.py demo --kind clean --output outputs/clean
python main.py evaluate
```

离线入口默认使用 EGL，交互窗口使用 GLFW。推理自动选择 CUDA 或 CPU，可显式传入 `--device cpu`。在新环境中使用 Python 3.12，按机器安装适合的 PyTorch 后运行 `python -m pip install -r requirements.txt`。代码依赖同级 `../mujoco-sim/` 和一份 TissueLab 导出的组织模型。当前只在 Ubuntu、MuJoCo 3.8.1 下完成整套验证。

## 三个视觉工具

仅使用视觉时注册 [TOOLS](surgical_rua_harness/tool_registry.py)。下面的例子在本子工程内运行，未进行模型联网调用。

```python
import os

os.environ.setdefault("MUJOCO_GL", "egl")
from blood_perception.segmentation.inference import BloodSegmenter
from simulation.environment import make_scenario, film_camera
from surgical_rua_harness import SurgicalRUAHarness, TOOLS

scene = make_scenario(seed=40)
model = BloodSegmenter("checkpoints/blood_unet.pt")
with film_camera(scene) as camera:
    tools = SurgicalRUAHarness(camera.capture, model)
    scene.step(5.0)
    obs = tools.observe_scene()
    result = tools.detect_blood(frame_id=obs["frame_id"])
    for item in result["regions"]:
        target = tools.localize_blood(item["id"], frame_id=obs["frame_id"])
        print(target)
        xyz_m = tools.manager.point_cloud(item["id"])
```

| 接口 | 返回与约定 |
| --- | --- |
| `observe_scene()` | 刷新同步观测，返回实际 RGB 数组、相机名、仿真时间和帧号 |
| `detect_blood(frame_id=None)` | 只将 RGB 输入网络。返回布尔掩码、全画面覆盖比例、区域数和按面积排序的区域列表。区域含 ID、面积、二维中心、包围框、标签值和平均前景概率 |
| `localize_blood(target_id, frame_id=None, sample_count=0)` | 使用该帧深度和标定，返回米制世界坐标、目标像素、可见表面单位法向、轴向深度中位数、世界坐标包围盒、有效深度比例和保留点数 |

同一帧只推理一次。仿真推进后重新调用 `observe_scene()`，传入旧帧号时会拒绝请求。ID 由相邻帧掩码重叠关联，重置、完全遮挡或区域分裂时可能重新分配。不要假定最大的区域总是 `blood_001`。分数是网络概率的区域均值，未经置信度校准。

`tools.call("observe_scene")` 等价于调用对应工具并将图像转换成 PNG 数据 URI。对接 VLM 时，将 `rgb` 送入图像输入通道。用 `list(TOOLS.values())` 获取调用模式。纯视觉注册表不含深度、标签、物理状态或控制接口。宿主端可用 `tools.manager.get_blood_targets(require_normal=True)` 批量筛选。

`status` 为 `ok` 时同时存在位置和法向。`insufficient_normal` 表示存在位置但局部点不足或拟合退化。`insufficient_depth` 表示过滤后没有可靠三维点。缺失值为 `null`，不使用零坐标代替。目标点只描述观测表面，不包含吸引距离、姿态指令或任何操作许可。

## Phase 1–6 感知模块的实现与复现

1. [同步采集](blood_perception/camera_interface.py) 使用假人上方的固定透视相机 `abdomen`，默认 640 × 480。每次 `capture()` 把 RGB、深度、仿真时间和当前外参保存为一帧。无独立仿真线程锁，调用方应在两次仿真步之间或已有场景锁内采集。各 `get_*` 接口访问最近快照。动态安装相机的位姿每次重新读取。
2. [仿真标注](blood_perception/dataset/annotation.py) 在同一渲染场景额外执行可见几何体分割。已有液膜使用独立的 `blood_film` 网格和纹理，干燥三角形会收起。标签按几何体 ID 与类型生成，遮挡处自动排除，也可识别命名为 `drop_*` 的独立粒子。训练集生成器使用现有场景生成器的液膜。训练专用 `get_blood_ground_truth(camera, frame)` 返回掩码，`truth.points_world(frame)` 提供真值掩码对应的可见点云。推理端 [PerceptionState](blood_perception/perception_manager.py) 不读取这些信息。
3. [U-Net](blood_perception/segmentation/model.py) 只接收 RGB，训练使用 BCE 和 Dice 损失之和。训练集中采样局部裁剪，验证使用全幅图并选择概率阈值和最佳轮次。推理默认保留不少于 12 像素的八连通区域。[权重](checkpoints/blood_unet.pt) · [训练曲线数据](checkpoints/blood_unet.json)。
4. [定位](blood_perception/localization/point_cloud.py) 剔除无效深度、边界和深度突变点。细血痕按邻域支持度回退。取离各坐标中位数组成的位置最近的实测点，在 4 mm 内选最近的至多 16 个点做 PCA，至少需要 6 个点。法向统一朝向相机。当前独立液膜测到的是血液可见表面，无法据此还原被遮挡的组织表面。
5. [工具接口](surgical_rua_harness/agent_interface.py) 仅要求传入获取 `Observation` 的回调和分割器。使用自有相机时需提供已像素对齐的 RGB-D、标定与同一时刻的位姿。
6. [系统评估](validation.py) 在推理结束后才读取测试标签。已知距离平面、移动相机、组织射线交点和法向对照分别检验几何误差。

相机采用像素中心为整数、左上为原点的约定。RGB 是 `uint8[H,W,3]`，深度为 `float32[H,W]`，单位米。实测经典 Renderer 已返回沿光轴的线性深度。使用[渲染视锥](https://mujoco.readthedocs.io/en/stable/programming/visualization.html)换算内参，关闭本采集上下文的多重采样，避免倾斜面上深度取自不同子像素。相机局部系中右、上、后分别为 +X、+Y、+Z。[反投影](blood_perception/localization/camera_geometry.py) 使用 `P_world = R_world_camera @ [X_cv, -Y_cv, -Z_cv] + t_world`。

### 从头采集和训练

```bash
python main.py collect --data outputs/new_data --count 100 --frames 5 --seed 2026
python main.py train --data outputs/new_data --epochs 32 --batch 24 --seed 42 \
  --checkpoint checkpoints/new.pt
python main.py evaluate --data outputs/new_data --checkpoint checkpoints/new.pt \
  --output outputs/new_eval
python main.py demo --checkpoint checkpoints/new.pt --output outputs/new_demo
MUJOCO_GL=egl OMP_NUM_THREADS=4 python -m unittest discover -s tests -v
```

默认数据集目录为 `blood_dataset/`。采集命令拒绝写入非空目录。可重复指定 `--tissue` 轮换组织。随机化包括出血数量、时间、流量、血液色调、组织纹理增益、相机轨道角与视场、灯光和吸引管遮挡。按场景种子划分，训练与验证、测试不共享场景。每个场景内的相邻帧留在同一集合。不同集合可能共用组织网格，如需测试跨组织泛化，应使用独立的组织数据。

| 路径 | 内容 |
| --- | --- |
| `blood_dataset/scene_*/` | `rgb/*.png`、`depth/*.npy`、`masks/*.png` 按帧名配对，`camera/camera_params.json` 逐帧记录时间与标定，`metadata.json` 包含仿真真值与随机化配置 |
| `blood_dataset/{train,val,test}.txt` | 各集合的场景文件夹名 |
| `outputs/camera/` | RGB、米制深度与标定文件 |
| `outputs/demo/` | 对照图、可选 MP4，以及末帧的 RGB-D、概率图、二值掩码、标签图、标定、目标 JSON 和按 ID 索引的 `clouds_world_m.npz` |
| `outputs/evaluate/` | 汇总指标与逐帧 IoU、真值像素、预测像素和命中数 |

本机生成的数据集、权重和演示输出放在本子工程内，默认由 Git 忽略。新克隆的工作区需自行采集训练或复制本地权重。训练前指定新的 `--checkpoint` 可避免覆盖原模型。无权重时不会回退到真值或颜色阈值。

## 本机验证结果

使用 TissueLab 的一套组织模型、100 个不同种子的仿真场景和 500 帧图像。70 个训练场景、15 个验证场景、15 个测试场景。采集阶段共有 11 个纯净场景和 35 个把器械置于出血源上方的场景。训练 32 轮，验证集选择阈值 0.5。下表使用 75 张独立测试帧和实际后处理参数。

| 项目 | 结果 |
| --- | --- |
| 像素级汇总 Dice / IoU | 0.9764 / 0.9539 |
| Precision / Recall | 0.9842 / 0.9688 |
| 有血帧中整帧 IoU ≥ 0.5 | 60 / 64，93.75% |
| 无血帧误报 | 0 / 11 |
| 预测区域、可定位区域、可估法向区域 | 185、182、181 |
| 预测血液像素的原始深度有效率 | 100%，不含几何过滤的影响 |
| 三维点重新投影命中真值掩码 | 182 / 182，分布在 62 张有血帧中 |
| 分割及后处理耗时中位数 | 10.51 ms |
| 已采集 RGB-D 到全部目标的耗时中位数 / P95 | 15.46 / 24.97 ms，RTX 3090，已预热，不含渲染、磁盘、VLM 和序列化 |
| 126 个组织射线交点的三维误差中位数 / P95 | 0.238 / 0.396 mm |
| 126 个组织局部拟合法向与网格面法向的夹角中位数 / P95 | 1.49° / 8.64° |
| 174 对区域掩码对应代表点的偏差 P95 | 1.577 mm，按连通域 IoU > 0.5 匹配，两侧使用同一个三维估计器 |

几何测试在静态组织和移动相机上单独完成。实际分割误差与目标遮挡会额外影响定位。4 张未达到 IoU 门槛的阳性帧仅有 1 至 70 个真值血液像素，其中 2 张没有检出。当前结果仅反映这一套仿真组织和渲染条件。尚未验证跨器官、真实腹腔镜影像、烟雾或真实传感器噪声下的效果。没有设定临床或机器人安全阈值。
