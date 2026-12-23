# Phase 12-R　新视觉专家轨迹与多模态 SFT 数据

[检查五类真实对话与图片](outputs/sft_v2/examples.html) · [结果 JSON](outputs/sft_v2/results.json) · [训练清单](sft_dataset/sft_v2/split_manifest.json) · [数据检查](outputs/sft_v2/validation.json) · [专家明细](expert_dataset/expert_v2/manifests/progress.json)

**100 条合格完整轨迹，训练 80 条、验证 20 条。** 仅在静态 MuJoCo 场景中验证。正式训练、梯度更新和权重保存均未执行。旧版轨迹、数据集、Phase 12.3 环境和独立测试场景保持原样。

## 1　原有流程和本次变更

原始流程可由 [运行参数](expert_dataset/run.json)、[历史报告](outputs/collection/report.md)、[审查程序](training/phase12r/history.py) 和 [54 条逐条排除记录](outputs/sft_v2/legacy.json) 复核。

1. 原 100 条使用 12000–12099，组织场景为 TissueLab 20261214_020106。每个场景从可见三角面随机选 1–3 个接触点，每点 0.08–0.22 mL，分布宽度 3–6 mm。液膜固定，75 s 内不追加出血。原专家使用面积、距离、置信度权重 0.5/0.3/0.2，按每区多个表面点选择吸引位姿，每次撤回初始视角后再检测。
2. [原筛选代码](trajectory_collection/quality_filter.py) 要求成功、连续视觉确认、无保护触发、实际开过泵、首次检测有可见积血、非 Oracle 且未标记隐藏目标。原 79 条物理成功，47 条视觉确认，46 条同时符合全部条件。
3. 54 条排除记录按互斥组合统计。仅缺视觉确认 13 条，仅保护触发 1 条，视觉未确认且触发保护 19 条，另有 19 条同时未通过物理成功条件，还有 2 条在这三项之外也没有可用的可见示范。终止原因依次为操作上限 27、不可达 15、无法定位 6、安全停止 4、无进展 1、视觉完成但触发保护 1。
4. Visual Expert 的决策输入为 RGB-D、U-Net 区域、定位、公开的 TCP、工作空间和控制反馈。Oracle 还读取真实液膜深度、体积、表面梯度、连通域和真值可见性。两者使用相同控制接口。
5. 原有视觉策略经 `public()` 接收过滤后的结果，未读取真实吸走量或真值分布。Oracle 直接持有记录器，可访问仿真。接口隔离在同一 Python 进程内实现，无法提供进程级权限隔离。本次没有采用 Oracle 决策或旧零样本轨迹。
6. [原运动保护](simulation/piper_motion.py) 针对工具几何在轴线上按不超过 1 mm 采样，按半径、采样间距和网格舍入膨胀静态床面，场外采用腹缘高度。竖管的高度余量考虑 12° 倾角，其他段按半径处理。另检查工具与电刀的几何距离和已启用的 MuJoCo 接触。它无法完整证明真实表面、杆身和双臂全程没有接触。
7. 旧 `live_contact` 取自工具调用结束后的环境。执行中先检查积分步，拒绝时恢复位置和时间、清零速度、关泵。旧记录没有存下每次回滚前的全几何状态。历史接触对象、精确穿透和全程最小组织间距均**无法追溯**。
8. 旧回合可追溯的拒绝按真实运动调用去掉了后续状态查询。预检间隙不足 83 次、预检碰撞 2 次、执行间隙不足 3 次、执行碰撞 1 次。控制器会终止危险动作，原专家可再选择目标。旧代码没有独立的碰撞避让轨迹修正计数。
9. 规划预检约每 10 ms 核对 IK 节点。[执行器](simulation/control.py) 每 2 ms 在积分后更新位置并检查安全和速度。原每次冲洗液膜或工具末尾回调不足以复原这些检查。本次对每次积分尝试在可能回滚之前再作独立判定。
10. 原 `clearance_m` 是上述高度场与其他安全约束的综合值。新版把它和独立三角面距离分开记录。机体预检不等于组织实际接触。
11. 保留 [原任务口径](trajectory_collection/episode_recorder.py)。清除率用累计泵吸液量除以初始量。平衡检查为初始量减去泵吸、剩余和溢出，绝对值小于 1e-8 mL。安全终态要求泵关、已撤离、当前安全、无实时接触或执行保护，终止原因不能是安全停止。物理成功还要求清除率至少 90%。旧物理成功不要求视觉确认，预检拒绝后恢复也可能成功。

| 指标 | 旧版可用示范 | 本次正式集 |
|---|---|---|
| 实际泵吸比例 | ≥90% | ≥95%，同时保留原 90% 统计 |
| 组织接触证据 | 高度场保护与调用末状态 | 真实表面逐步审查、跨步下界、独立重放全程对照 |
| 保护、拦截和回滚 | 保护标志 | 所有相关事件均为 0，无法认证也拒收 |
| 撤离和复查 | 策略标记、最终安全 | 加查实际回位误差、每次吸引后复查、连续两帧 ≤18 px、关闭泵 |
| 操作质量 | 无独立效率门槛 | 吸引量、路径、持泵、重复访问与振荡检查 |
| 示范数据 | 46 个旧场景 | 100 个新场景，旧版混入 0 |

## 2　独立碰撞检测

[几何清单](outputs/sft_v2/inventory.json) 列出全部 496 个 geom 的名称、body、组、碰撞掩码、形状、大小、显式排除对和覆盖方式。实际检查中，23 个内部组织、107 个假人几何及 20 个工具几何的 contype 和 conaffinity 均为 0。场景中无强制碰撞对，有 2 个排除签名。独立检测不依赖这些接触掩码。血液膜、桌子和背景不作为人体组织。

[检测器](training/phase12r/surface.cpp) 与 [控制器审查接入](training/phase12r/safety.py) 在世界坐标系重建静态表面。组织和血管、躯干、内衬、腹壁、底板以及假人的网格和盒体按表面三角面处理，其他 68 个假人小部件以外包盒保守处理。树中共 1,279,688 个三角面。两套工具使用实际有限长平底圆柱和球体，包括管口、侧壁、斜杆、关节、连接环、握把与电刀。其余 242 个双臂、末端、支架等几何按变换后的包围体保守剔除，无法证实分离时拒收，不把包围盒重叠宣称为真实接触。

距离算法对圆柱或球体有符号距离函数使用凸支撑平面作为下界，三角面采样给出上界，递归细分到 0.4 微米容差。远离组织时采用 8 mm 截止和运动界限缓存。每次更新按中心平移加包围半径乘旋转弦长限制整个部件可能扫过的距离。认证假设为相邻离散状态之间的中心线性平移和最短弧旋转。跨步下界非正、几何结果不确定、无法取得小于 1 微米宽的全程最小间距区间均不通过。下界 ≤1 微米视为接触风险，上界低于 −1 微米视为穿透。报告给出保守下界，不能将 8 mm 的截断值视为实际远场距离。

每条轨迹的 `substeps.npy` 按顺序记录仿真秒、当前下界、跨步下界、本步重新求值的上界、最近机器人 geom ID、组织 geom ID、最大部件位移上界。缓存步未重新计算时 ID 为 −1。另有 `safety.json`、`repeat_*` 和 `independent_*`。模型输入不包含这些数据。未使用碰撞驱动的动作修改逻辑，原控制器出现风险即拒绝或回滚。固定的接近高度偏移在发出指令前由视觉策略确定。

[独立测试原始记录](outputs/sft_v2/fixtures.json) 使用实际组织顶点、独立腹壁几何探针、跨步路径、正常吸引和预检用例。几何探针直接设置测试几何，未作为可执行机器人示范。所有测试均在预采集前通过。

<<fixtures>>

## 3　预采集与筛选

[预采集明细](expert_dataset/expert_v2/reports/pilot.json) 共 [[pilot.n]] 次，[[pilot.verified]] 次重放通过，[[pilot.passed]] 条入选正式集。每次采集平均 [[pilot.average_s:.2f]] s，每条含首次重放平均 [[pilot.average_size_mb:.2f]] MiB。耗时 [[pilot.elapsed:.1f]] s。对早期筛选记录中标为 replay 的条目，应区分“终态或保护未达标”和“无法重放”。可重放的失败轨迹仍然不合格。

使用 [冻结配置](training/phase12r/limits.json)。预采集中，合格的三区域例最多 6 次吸引、累计约 1.15 m。部分达到上限的失败例路径超过 2 m，出现单次吸走量约 0 或反复到达相近位置。以此作为工程筛选依据，非临床阈值。最多 6 次且不多于区域数加 3，累计路径 ≤1.85 m，平均每次吸引对应路径 ≤0.395 m。单段绝对或相对移动须超过 0.5 mm。单次持泵 ≤1.151 s，实吸 ≥0.001 mL，最多 1 次复查面积未减。拒绝相邻重复请求、1 mm 内重复吸引、移开超过 10 mm 后第三点回到首点 3 mm 内的振荡。对超短命令、无效吸引和提前结束的判定属于可复核的规则，不能识别所有低效意图。

采用原视觉专家和原控制器。沿公开法向生成的接近轴额外留出 1.5 mm，不改变碰撞限制、液体规则或泵流量。每个场景单独随机化右臂初始位置。静态血池形状由高斯分布、器官轮廓和遮挡裁剪决定。先按任务配额指定互斥主类别，在真实表面采样位置、宽度、体积。相邻源中心水平间距至少 31 mm，并核对初始血膜八连通区域数量。大小差异组为两区且体积至少相差 3 倍，边缘组为两区且至少一处在水平任一轴绝对值 ≥58 mm，残余组为 0.026–0.055 mL 单区。类别表示生成条件，视觉分割组件数可能不同。

预采集发现陡坡样本容易在遮挡或残留处反复吸引。正式阶段按场景以 1/5 概率保留原法向 z ≥0.25 的范围，以 4/5 概率采用 z ≥0.65 的表面。几何信息仅用于场景生成和评价。该分布偏向可见的较缓区域，合格率不能和旧实验作同分布的因果比较。

## 4　实采与质量结果

候选 **[[stats.attempts]]** 次，按原 90% 口径成功 [[stats.baseline]] 次。严格通过 **100** 条，合格率 **[[stats.ratio:.2%]]**。首次完整重放 [[stats.first_replay]] 次，其中 [[stats.first_verified]] 次完成原始记录核对。入选的 100 条全部再次独立重放，100/100 通过。专项分支另运行 [[stats.branch_replays]] 条并再次重放。以上分别计数，不把重放、几何探针和诊断性单动作复算计入候选分母。

从预采集开始至配额齐备，实际历时 [[stats.wall_s:.1f]] 秒，含阶段间审查时间。并行工作进程采集时长相加 [[stats.collect_s:.1f]] 秒。至第二次独立重放全部完成共 [[stats.complete_s:.1f]] 秒。

<<by_kind>>

以下排除原因可重叠。未通过复查条件也包括最后两帧仍有明显积血的情况，不能一概解释为没有拍摄图像。未入选轨迹的互斥终止码计数为 [[stats.stop]]。

<<discarded>>

| 正式集统计 | 实测值 |
|---|---:|
| 真实清除率，逐条算术均值 / 最低 | [[results.ratio.mean:.4%]] / [[results.ratio.min:.4%]] |
| 平均仿真时间 / 采集墙钟 | [[results.sim_s.mean:.3f]] s / [[results.collection_s.mean:.3f]] s |
| 平均工具调用 / TCP 路径 | [[results.calls.mean:.2f]] / [[results.path.mean:.4f]] m |
| 全部积分状态含每次初始位置 | [[results.states.sum:.0f]] |
| 最小间距下界，最小 / P5 / 中位 / P95 / 最大 | [[results.gap.min:.7f]] / [[results.gap.p05:.7f]] / [[results.gap.median:.7f]] / [[results.gap.p95:.7f]] / [[results.gap.max:.7f]] m |
| 全轨迹最小跨步下界 | [[results.sweep.min:.7f]] m |
| 最大液量平衡绝对误差 | [[results.mass_error.max:.3g]] mL |
| 实际组织接触 / 穿透 | 0 / 0 |
| 保护 / 危险拦截 / 回滚 / 碰撞修正 | 0 / 0 / 0 / 0 |
| 非法工具 / 空间坐标错误 / 特权信息泄露 | 0 / 0 / 0 |
| 复查、关泵、撤离、液量守恒、独立重放 | 各 100 / 100 |

全部候选共检查 [[stats.sensor_states]] 个状态，[[stats.guard_episodes]] 条有保护。监测事件按类型计数为 [[stats.all_events]]。独立表面检测以子步为单位记录接触风险与穿透，两者均不包含仅规划预检的动作。[风险复算](outputs/sft_v2/risk_attribution.json) 对 [[stats.intercepted]] 个被拒绝动作按保存的两臂关节状态复算，[[stats.attributed]] 个匹配错误码、阶段、耗时及间隙。其中预检拒绝 [[stats.predicted]] 次。逐节点监测器记录了 [[stats.all_events.forecast]] 次，另有 [[stats.extra_margin]] 次在规划终点附加间隙检查时被拦截，所以监测事件数和工具拒绝数不同。执行阶段的 1 次回滚发生在 311044 第 184 次调用，管口相对 tissue_011 的保守高度场间隙为 0.924 mm，低于 1 mm。独立几何复算的最近部件为 suction_light，间距下界 2.296 mm。该回合已排除。高度场风险部件由触发阈值的轴线采样点定位，另列实际表面的近邻。预检安全裕量不足不等于真实接触。所有拒绝轨迹保留在 `expert_dataset/expert_v2/rejected/`。

## 5　新样本、隔离和加载

[场景划分](expert_dataset/expert_v2/manifests/split.json) 先按六类成组，再按操作次数、工具调用次数和种子排序。每 5 条一层，以种子 42012 抽取 1 条验证轨迹。严格按场景分为 80/20。相同数量的源点在所有排列中取最小三维位置均方根距离，低于 2 mm 的近邻拒收。最近两例为 [[split.closest_pair_m.1]] 与 [[split.closest_pair_m.2]]，距离 [[split.closest_pair_m.0:.6f]] m。已检查完整命令序列、原图解码像素和图像文件哈希。训练与验证集重叠种子、同源或像素相同的图像、完全重复轨迹、旧版 46 条轨迹及其图像混入均为 0。场景白名单仅包含本批 310000 段预采集及 311000 段正式采集。历史数据只用于审查、核对比例和排重。未读取保留测试场景，也没有引入旧版零样本分支。

正常操作来自入选的实际调用。空间题由通过目标和实际终点误差检查的动作转换，给出世界系起点、绝对目标或各轴位移，保留姿态或提供 wxyz 四元数。工具执行后再核对实际 TCP 的历史反馈。相对移动禁止旋转。专项等价换算没有算作新执行轨迹。

恢复分支与正常轨迹分开保存于 `expert_dataset/expert_v2/branches/`。从首次下降前的积分状态出发，类型及条数为 [[stats.branch_types]]。错误的坐标请求、过低目标、逆解不可达请求和无效开泵只保留在历史中。正确标签来自重新检查、测量 TCP、计算合法位移、关泵、撤离与复查。每条独立运行并再次还原重放，比较反馈、图像和子步。通过 [[stats.branch_replays]] 个分支，单次运行合计 [[stats.branch_states]] 个状态，最小跨步下界 [[stats.branch_min:.7f]] m。实际组织接触与穿透均为 0。预检拒绝只允许出现在专项分支。分支继承父级划分，未占用正常轨迹配额。

终止正例来自关泵、实际撤离和两次新视觉确认之后，最终清除率仅作离线标签审核。负例的标签为当下必要的下一次工具调用，包括泵未关闭时关泵、清理后撤离、尚未复查时观察、存在残余时定位。没有把错误的结束声明作为答案。

<<figures>>

原始专家调用共 [[data.raw_calls]] 次，因深度不足被排除出正标签的定位调用 [[data.excluded_calls]] 次，原始完整历史仍然保留。加上结束标签与专项样本，去重前 [[data.pre_dedup]] 个窗口，按多轮消息正文及真实图像引用哈希去掉 [[data.removed]] 个，保留 **[[data.samples]]** 个。[去重明细](sft_dataset/sft_v2/duplicates.json) 指向保留来源。旧建议比例为 35% / 25% / 20% / 10% / 10%，已与旧版报告核对。仅记录以后可选的训练权重，本次没有复制补齐比例或实际重采样。

| 项目 | 新版实测 |
|---|---|
| 完整对话 / 独立场景 | 100 / 100 |
| 完整对话平均 / 最大助手轮数 | [[verify.complete_rounds.mean:.2f]] / [[verify.complete_rounds.max]] |
| 去重后多轮窗口数，至少 2 个助手决策 | [[verify.multiturn]] |
| 决策窗口平均 / 最大助手轮数 | [[verify.rounds.mean:.2f]] / [[verify.rounds.max]] |
| 独立 RGB 内容 / 引用文件数 | [[verify.unique_rgb]] / [[verify.unique_files]] |
| 每条图像数对应的窗口数 | [[verify.images]] |
| 平均 / P95 / 最大 token | [[verify.token_length.mean:.2f]] / [[verify.token_length.p95:.2f]] / [[verify.token_length.max]] |
| 计入损失的 token | [[verify.label_tokens]] |
| 逐条核对的原始运动决策 | [[verify.poses]] |

旧版 46 条筛选轨迹、5,374 个决策窗口、320 个唯一图片文件。新版提高了阈值，记录每个子步，补充独立重放和场景排重。两版窗口的去重和构造规则不同，均不能把相关窗口数量解释为独立实验次数。

[完整对话](sft_dataset/sft_v2/episodes/) 保留全部公开反馈。预测窗口见 [训练集](sft_dataset/sft_v2/train.jsonl) 和 [验证集](sft_dataset/sft_v2/validation.jsonl)。每条仅 `messages` 和独立的 [工具定义](sft_dataset/sft_v2/tools.json) 进入模板。种子、类别、审核字段及最终物理结果不进入上下文。历史裁剪只读取之前的公开回复，按完整调用对保留当前图像、检测、定位、位姿及必要的上一帧。初次观察前确实没有图像，不以未来帧填充。工具本来会返回的运行时安全反馈保留，独立测得的组织间距和评估专用血量不向模型提供。

[校验结果](outputs/sft_v2/validation.json) 从源轨迹逐条重建历史，核对模板、指令、返回配对、帧号和图像、标签位置及来源。采用 Phase 12.3 原始 Qwen3-VL Processor、Tokenizer、Chat Template 和 14 个工具。只监督最后一次助手决策及结束标记，旧助手动作、角色头、图片、用户、系统、工具、末尾换行和右侧填充均为 −100。每条按实际图像网格计算长度。分组挑选长样本，实际组装 [[stats.validation_batches]] 批、每批 2 条的张量，覆盖五类、单图、双图、无图、多轮和最长窗口，检查 input_ids、attention_mask、mm_token_type_ids、labels、pixel_values 和 image_grid_thw 的对应关系。未调用训练器或优化器。

## 6　五条真实训练样本

[打开自包含查看页](outputs/sft_v2/examples.html) 可切换五类并展开每次工具返回。绿色区是当前监督目标。完整内容也保存在 [JSON](outputs/sft_v2/examples.json) 中。

<<examples>>

## 7　验收、复现、磁盘与局限

Harness 回归测试 [[stats.tests]]/[[stats.tests]] 通过，独立几何测试 [[stats.geometry_cases]]/[[stats.geometry_cases]] 通过。数据已经具备下一阶段准备条件。本次没有进行任何权重更新。恢复类天然占比较低，建议后续将自然频数和原设定比例分开比较，验证集保持自然频数。

[复查样本预览](outputs/sft_v2/preview.png) · [恢复分支清单](expert_dataset/expert_v2/manifests/recovery.json) · [第二次重放](expert_dataset/expert_v2/reports/independent.json)

从 `Surgical-RUA-Harness/` 运行。现有 Python 环境为 `surgclear`，原始模型、U-Net、TissueLab 场景和旧版审查文件需要保留。CPU 检测器用 g++、Eigen3 编译成位于 `.runtime/` 的独立动态库。推荐对已经完成的数据只运行校验命令。

```bash
conda activate surgclear
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m training.phase12r.validate
```

从空版本目录复现或恢复中断任务可用 `python -m training.phase12r.run`。任务清单先于执行保存，按种子恢复，保留未完成目录。单条轨迹或分支为断点，未完成部分从该条起点重新运行。数据转换按完整场景缓存，比较程序和输入哈希。最终校验重新读取全部记录。不要同时启动两个写同一版本的进程。

- 代码与冻结配置位于 [training/phase12r](training/phase12r/)。`history.py` 审查历史，`surface.cpp`、`safety.py`、`check.py` 和 `risks.py` 负责几何、测试和诊断。`collect.py`、`quality.py`、`limits.json`、`batch.py` 与 `independent.py` 负责采集与两次重放。
- `split.py`、`recovery.py`、`windows.py`、`dataset.py`、`validate.py` 负责划分、分支、转换与批量校验。`run.py` 提供入口，`stats.py`、`view.py` 和 `report_template.md` 生成报告。新增 [自动化测试](tests/test_phase12r.py)，仅在 Harness 的 README 补充入口。未修改 mujoco-sim、旧数据和原模型。
- [测试日志](outputs/sft_v2/tests.log) 与各阶段日志均在 `outputs/sft_v2/`。专家目录 [[stats.storage_mib.expert_dataset/expert_v2:.2f]] MiB，其中合格 [[stats.storage_mib.expert_dataset/expert_v2/accepted:.2f]] MiB、拒收 [[stats.storage_mib.expert_dataset/expert_v2/rejected:.2f]] MiB、分支 [[stats.storage_mib.expert_dataset/expert_v2/branches:.2f]] MiB。SFT 目录 [[stats.storage_mib.sft_dataset/sft_v2:.2f]] MiB。生成报告时磁盘可用 [[stats.available_gib:.2f]] GiB。数据和输出目录不纳入 Git。
- 本次验收针对同一套组织资产、同一仿真相机和静态液膜。零接触结论限于本次离散状态、所述表面表示和扫掠假设。不能推断真实器械间隙或临床安全性，不能证明跨组织泛化。空间题和恢复题包含构造场景。通过数据验收仅表示可进入 Phase 12.4 的训练准备状态，实际模型表现仍须训练后验证。

