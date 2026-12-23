# Phase 9–10 · 静态积血规则专家和轨迹采集

[交互式报告](outputs/collection/index.html) · [回合统计](outputs/collection/report.md) · [逐回合 CSV](outputs/collection/episodes.csv) · [原始数据索引](expert_dataset/dataset_index.json) · [通用多轮示范](outputs/collection/demonstrations.jsonl)

## 第一次查看

在 Surgical-RUA 工程根目录执行。

```bash
conda activate surgclear
cd Surgical-RUA-Harness
xdg-open outputs/collection/index.html
xdg-open outputs/expert/visual.mp4
```

交互报告可直接在本机打开。选中回合后拖动时间轴，展开每步的决策、入参和返回值。图像只在专家主动观测时更新，开始观测之前没有当前帧。视频使用 MuJoCo 重新执行动作，展示帧和停留画面不会增加专家的工具调用数。移动数据时请保持 `outputs/collection/` 与 `expert_dataset/` 的相对位置。

| 同一静态场景，种子 12025 | 视觉专家 | Oracle 专家 |
| --- | ---: | ---: |
| 初始血量 | 0.4664 mL | 0.4664 mL |
| 实际清除率 | 98.38% | 98.53% |
| 吸引次数 | 4 | 3 |
| 工具调用次数 | 111 | 86 |
| 仿真时间 | 25.59 s | 18.28 s |
| 末次 U-Net 可见像素 | 12 | 67 |
| 查看回放 | [视觉视频](outputs/expert/visual.mp4) | [Oracle 视频](outputs/expert/oracle_12025_weighted_score_multi.mp4) |

本例用于检查两条决策路径的差别。Oracle 使用了至少一个未通过视觉支持检查的目标，已记录在独立评价通道并排除在训练示范外。单例不能说明哪种策略在整个分布上更好。

## 运行专家

以下命令均在本子工程运行。默认组织来自最新 TissueLab 记录，复现本次结果可增加 `--tissue ../TissueLab/asset/20261214_020106`。需要本地权重 `checkpoints/blood_unet.pt` 和同级 `../mujoco-sim/`。

```bash
python main.py expert --seed 12025 --video
python main.py expert --expert oracle --seed 12025 --video
python main.py expert --seed 12003 --selector nearest_first --strategy single
python main.py expert --seed 12025 --weights 0.5 0.3 0.2 --pools 2 --output outputs/custom
python main.py expert --seed 12025 --transport --output outputs/moving
```

- `--selector` 可选 `largest_first`、`nearest_first`、`confidence_first` 或默认 `weighted_score`。综合分为面积权重乘相对面积，减距离权重乘相对距离，再加置信度权重乘区域置信度。面积和到实测 TCP 的三维距离分别以本轮候选最大值归一化。默认权重为 0.5、0.3、0.2。
- `--strategy single` 每轮取区域代表点。`multi` 每轮从当前可见点云中选取最多 10 个有间距的候选点，优先覆盖密集、未吸过且邻近组织隆起较低的局部表面。每次吸引后撤离并重新定位，后续动作使用最新帧。移动前确定同一小段动作的预接近位置和吸引位置，不复用上一轮点云。
- 静态任务从组织网格可见三角面随机抽取 1 至 3 个位置，每处 0.08 至 0.22 mL，按局部表面分布到液膜网格。默认冻结横向输运，保留液量扣除、入口方向和组织遮挡。可用 `--pools 1` 等指定数量。`--transport` 启用原有重力流动。两种模式均不再增加出血，持续出血控制尚未纳入本实验。
- 默认停止条件包括连续 2 帧总检出面积不超过 18 像素、达到 8 次操作尝试、连续 4 次无进展、候选耗尽、无法定位或接近 75 秒时限。分别通过 `--clear-frames`、`--clear-pixels`、`--operations`、`--stalls` 和 `--seconds` 配置。操作尝试计入预检拒绝，吸引次数按实际开泵计。控制器会为撤离和复查预留时间。
- 面积降幅小于前次面积的 2.5% 或不足 5 像素时，专家降低该目标的优先级。第二次失败后在本轮任务跳过该 ID。预检拒绝可回到观测位后重试。动态执行触发安全保护时立即关泵、停止继续运动，保留最后通过检查的姿态并标记失败。

## 采集、复查和导出

```bash
# 另建调试集
python main.py trajectories --data outputs/trial20 --output outputs/trial20_report \
    --seed 7000 --count 20 --workers 2

# 首批正式数据的配置
python main.py trajectories --data expert_dataset --seed 12000 --count 100 --workers 4
python main.py audit --data expert_dataset
python main.py export --data expert_dataset

# 逐条回放时重新渲染 RGB-D、运行 U-Net 并执行真实的仿真控制
python main.py replay expert_dataset/episode_000026 --video
python main.py replay expert_dataset --all --workers 4 --output outputs/collection
```

每个采集进程独占一个仿真和推理实例。默认 1 个进程，本机正式集用 4 个。显存或主存不足时优先减小 `--workers`。若采集意外中断，确认上一进程已停止，再用相同配置运行。完成的回合会复用，未完成的目录保存在数据集的 `interrupted/` 下并重新采集。参数不同请指定新的 `--data` 或单次实验的 `--output`，避免混入旧结果。不要同时启动两个写入同一数据目录的进程。

`audit` 检查工具白名单、参数、跨文件 ID、时间顺序、同帧检测与定位、图像尺寸、液量平衡、特权字段和最终泵状态，生成本地 HTML、Markdown、CSV 和 JSON。完整物理回放另行核对实际控制反馈、关节状态、累计路径、液量和图像，默认要求相同组织几何与权重哈希。不同硬件或推理后端可能引起掩码差异，校验器会报出不一致的步骤。批量回放中断且输入未改变时，给同一命令追加 `--resume` 可复用已通过的回合。数据或代码改变后应重新完整回放。

## 数据边界

[专家决策](experts/rule_based_expert.py) 使用与 RUA 相同的 14 个工具。`localize_blood(target_id, frame_id, sample_count)` 新增可选的同帧采样，范围 0 至 16，默认 0 保持原响应。姿态计算使局部 −Z 朝向选点，使用受限法向与控制器倾角约束。逆解、速度、工作空间及碰撞检查全部复用 Harness 控制器。专家场景还在目标位预检增加 0.45 mm 余量，运行中的间隙保护继续采用原控制器阈值。

[Oracle 专家](experts/oracle_expert.py) 可读取真实液膜分布、局部体积和地形，按真实积血簇估计吸引点，连续确认真实残量不超过初始量 2% 后可结束。它使用相同控制工具。Oracle 目标同时检查投影、可见真值掩码、预测掩码和深度一致性。所有 Oracle 回合默认只用于研究对比。

| 每回合文件 | 内容和用途 |
| --- | --- |
| `metadata.json` | 任务指令、随机种子、策略参数、模型哈希、设备和深度单位 |
| `scenario.yaml` | 可复现场景，含网格哈希、三角面及重心坐标、积血位置、体积、分布和输运开关。使用 YAML 1.2 支持的 JSON 表示 |
| `trajectory.jsonl` | 逐步记录调用前观测、决策代码、目标、工具名、参数、公开响应和时间。历史由前序记录恢复 |
| `rgb/*.png`、`depth/*.npy`、`masks/*.png`、`camera.json` | 每次观测的 RGB、米制轴向深度、U-Net 掩码及固定相机参数。按帧号复用，失效帧在观测中标记 `frame_valid=false` |
| `evaluation.jsonl` | 逐步真值、精确吸走量与 Oracle 决策，仅供评价和回放 |
| `metrics.json` | 体积平衡、清除率、保护事件、耗时、任务结果与筛选原因 |

原子控制工具仍向宿主提供精确液量。专家入口在返回给视觉策略和写公开轨迹前递归移除精确液量和流量反馈。额定流量与强度仍可读取。训练导出只写任务指令、按时间顺序排列的工具调用和公开返回，不包含场景真值、评价通道、选择分数和未来步骤的摘要。每行代表一条完整轨迹，媒体路径相对于数据集根目录，训练时应按回合划分集合，只让模型看到当前调用之前的历史。

## 首批结果

[详细实验报告](outputs/collection/report.md) 使用一套 TissueLab 组织与固定相机，种子 12000 至 12099。100 条静态任务中，79 条达到独立的物理成功标准。该标准要求实际吸走初始体积的至少 90%、液量守恒、关泵并安全撤离。溢出不计入吸走量。`--threshold` 只影响独立评价。专家没有使用真值来决定何时停止。

连续视觉确认的有 47 条，严格筛选后 46 条可导出，共 4,497 次工具决策。其余成功和失败回合全部保留。41 个回合触发过保护，其中 4 个执行中停机。接触统计只计算已接受的仿真状态，预检和被拒绝的物理步另行记录。本结果只反映这套仿真条件，未验证真实硬件或手术安全。

[批量回放结果](outputs/collection/replay_checks.json) 覆盖全部 100 条轨迹，共 13,342 次工具调用和 651 帧 RGB-D。[自动化测试](outputs/collection/tests_final.log) 共 29 项通过。

本地的 `expert_dataset/`、`outputs/` 和 `checkpoints/` 默认由 Git 忽略。迁移时需一并复制相应目录与组织模型。
