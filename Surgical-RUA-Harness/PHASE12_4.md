# Phase 12.4 · Qwen3-VL-8B-Instruct 监督微调

本次本地实验为 `baseline_01`，完成试训练与正式 SFT-V0，停在 Phase 12.4.2。按全部验证样本的监督 token 加权损失选择 Best，来自第 **1** 轮、第 **1100** 步，Loss **0.370916**。未合并适配器。没有进行完整离线决策评估、仿真闭环、独立测试或新一轮采样。

## 训练条件

- NVIDIA GeForce RTX 3090，PyTorch 2.11.0+cu130，CUDA 运行时 13.0，Transformers 5.22.2，PEFT 0.20.0，bitsandbytes 0.51.0。
- 本地基座 `Qwen/Qwen3-VL-8B-Instruct`，版本 `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`。总参数 8,810,770,672，参与更新的适配器参数 43,646,976，占 0.4954%。
- 仅 36 层语言模型的 q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj 共 252 个线性层注入 LoRA。基座、视觉与融合层冻结，使用 NF4 双重量化、BF16 计算及 FP32 适配器。前向使用 SDPA，梯度检查点开启，训练关闭 KV Cache 和拼接。实际范围见[全部模块清单](outputs/training/baseline_01/sft_v0/modules.json)及[量化和梯度信息](outputs/training/baseline_01/sft_v0/model.json)。
- 秩 16，Alpha 32，Dropout 0.05，无偏置更新。PagedAdamW8bit，学习率 0.0001，余弦衰减，预热 165 步，权重衰减 0.01，全局范数裁剪 1.0，种子 42。训练及验证微批量均为 1，累积 8。每轮 1,099 个完整组加末组 3 条，按组内有效标签总数归一化。
- [全量核验](outputs/training/baseline_01/preflight.json)覆盖 sft_v2 的 80 个训练场景与 20 个验证场景、557 张图。最长 4081 / 4096 token。仅监督当前 Assistant 决策及结束标记，保留历史但屏蔽其损失，未截断。[每类抽查五条的原始对话与掩码](outputs/training/baseline_01/mask_examples.json)。
- 每轮独立洗牌，按自然分布取样。每 250 步使用单独固定分层子集，每类 25 条。每轮末完整验证 2,242 条、101,407 个有效标签。全量和子集分别存储，选择权重时仅使用全量结果。

## 试训练

[独立验收报告](outputs/training/baseline_01/sft_smoke/reports/smoke.md)记录 100 次更新。初末单步 Loss 为 1.104931、0.223485，实测 0.208 条/s，峰值分配和保留为 9.544 / 9.785 GiB。第 50 步退出并在新进程验证优化器、适配器、调度和随机状态后继续，100 步顺序检查通过，LoRA 确实发生变化。试训练外推耗时 38.80 小时。

正式训练使用另一进程重新加载原始基座、按相同种子初始化 LoRA，初始指纹一致，优化器状态为空，调度器从 0 开始。详见[进程初始化证据](outputs/training/baseline_01/sft_v0/metrics/starts.jsonl)。

## 正式训练

| 指标 | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---:|---:|---:|
| 训练 Loss | 0.393650 | 0.277323 | 0.223381 |
| 全量验证 Loss | 0.370916 | 0.441115 | 0.466869 |
| 正常操作 Loss | 0.583678 | 0.710193 | 0.753964 |
| 三维空间推理 Loss | 0.058443 | 0.050511 | 0.053151 |
| 失败恢复 Loss | 0.727423 | 0.707429 | 0.704792 |
| 视觉复查 Loss | 0.000418 | 0.000727 | 0.000465 |
| 任务终止 Loss | 0.002209 | 0.001480 | 0.002120 |
| 训练访问次数 | 8,795 | 8,795 | 8,795 |
| 有效监督 token | 397,762 | 397,762 | 397,762 |
| 分配峰值 GiB | 9.503 | 9.503 | 9.503 |
| 保留峰值 GiB | 9.744 | 9.744 | 9.744 |
| 更新用时 h | 11.637 | 11.603 | 11.293 |
| 含验证、生成和保存适配器 h | 12.791 | 12.720 | 12.481 |
| 生成格式与参数合法 | 25/25 | 25/25 | 25/25 |

| 类别 | 训练第 1 轮 | 第 2 轮 | 第 3 轮 | 每次全量验证 | 验证监督 token |
|---|---:|---:|---:|---:|---:|
| 正常操作 | 5354 | 5354 | 5354 | 1351 | 58,298 |
| 三维空间推理 | 831 | 831 | 831 | 210 | 24,732 |
| 失败恢复 | 257 | 257 | 257 | 69 | 2,917 |
| 视觉复查 | 1028 | 1028 | 1028 | 276 | 8,482 |
| 任务终止 | 1325 | 1325 | 1325 | 336 | 6,978 |

- 实际更新 3,300 次，访问 26,385 条，合计 98,886,699 个输入 token，1,193,286 个有效监督 token。更新用时 34.533 小时，平均 0.212 条/s、795.4 输入 token/s。
- 验证 3.395 小时，轮末生成 3.59 分钟，完整检查点写入及校验 9.6 秒。训练进程累计 37.996 小时，初次初始化结束至训练完成的墙钟时间 37.993 小时，后者包括中断间隔。独立推理另计。
- GPU 峰值分配 9.503 GiB，峰值保留 9.744 GiB。更新边界温度最高 70 ℃，平均利用率 99.9%。报告生成时剩余磁盘 248.5 GiB。
- 有效日志未发现非有限损失或梯度，裁剪前范数 0.00001 至 7.56516。正式训练恢复 0 次，记录异常 0 条。[恢复与异常明细及核验](outputs/training/baseline_01/sft_v0/reports/verified.json)。
- 第 1→2、2→3 轮间训练损失下降、全量验证损失上升，有过拟合迹象。三次测量不能证明独立场景泛化能力。

## Best 独立推理

在 PID 1488768 中先用本地原始权重以相同 NF4 配置生成，再加载 Best。逐张量核对 504 个适配器张量。固定图文输入的首个预测位置，logits 最大绝对差 6.500000。25 组输出中 20 组生成 token 发生改变。

| 抽查类别 | 数量 | 原始格式合法 | Best 格式合法 | 原始选择正确 | Best 选择正确 | 原始参数符合 | Best 参数符合 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 正常操作 | 5 | 5 | 5 | 2 | 5 | 2 | 5 |
| 三维空间推理 | 5 | 5 | 5 | 2 | 5 | 1 | 3 |
| 失败恢复 | 5 | 5 | 5 | 0 | 5 | 0 | 5 |
| 视觉复查 | 5 | 5 | 5 | 1 | 5 | 1 | 5 |
| 任务终止 | 5 | 5 | 5 | 2 | 5 | 2 | 5 |
| 合计 | 25 | 25 | 25 | 7 | 25 | 6 | 23 |

[打开 25 组完整图文对照](outputs/training/baseline_01/sft_v0/examples/comparison.html) · [原始生成及逐条判定](outputs/training/baseline_01/sft_v0/examples/comparison.json)

每类各 5 组，使用同一批验证前缀、图像与贪心解码。专家答案仅供事后对比。参数符合要求工具一致，位置或相对位移误差不超过 1 mm，四元数允许反号且欧氏距离不超过 0.01，时长误差至多 0.02 秒，速度与强度误差至多 0.001，其他字段精确匹配。结束判断只比较状态。生成结果未在机器人上执行，格式和数值匹配不能证明可达性、安全性或闭环成功率。

### 本次运行复核

独立加载 Best 后，25 组生成 token 的哈希值逐条匹配第 1 轮现场记录。进一步要求参数精确一致、结束状态正确时，原始模型为 5/25，Best 为 18/25。放宽到上面的数值容差后分别为 6/25、23/25。下面两例超过位置容差。

| 工具 | 偏差 | 主要误差 |
|---|---:|---|
| `move_to_pose` | 12.130 mm | 世界坐标 Z 比专家目标高约 12.105 mm |
| `move_relative` | 14.124 mm | X 方向少移动约 14.124 mm，方向一致 |

第 2、3 轮在同一组 25 例中均有 25 例满足容差，但正常操作类全量验证损失从 0.583678 升至 0.753964。该类占全量验证监督 token 的 57.5%，其损失上升是总验证损失升高的主要来源。后两轮在这组生成抽查中的优势不足以改变按全量验证损失选取 Best 的规则。

任务终止类 5 条中只有 1 条要求直接输出结束状态。该例原始模型要求继续移动，Best 与专家均输出已完成。其余 4 条考查结束前的动作。这组结果不足以估计提前终止率。样本固定取自验证集，后续独立评估仍需验证模型能否在自身先前动作造成的状态下完成任务。

### 实施记录

- [9 项 CPU 测试](outputs/training/baseline_01/checks/tests.log)全部通过。试训练和正式阶段均未发生 OOM，未删减任何图像或监督动作。第 50 步退出属于预定恢复验证。
- 为降低首个 250 步周期内意外中断的重算成本，第 1 步另存一次。正式训练共写入 17 次，滚动保留第 3000、3250、3300 步的完整状态。
- 仅使用本机模型与数据。训练过程有[逐分钟监控](outputs/training/baseline_01/monitor.jsonl)。最后一次更新时优化器 ETA 已归零，仍有在途验证。进度查询已加入当次剩余验证耗时估算。训练脚本和参数未因这一显示修正改变。

## 交付文件与复现

- [试训练配置](training/sft/configs/sft_smoke.yaml) · [正式配置](training/sft/configs/sft_v0.yaml) · [解析后配置](outputs/training/baseline_01/sft_v0/config.json) · [采样顺序](outputs/training/baseline_01/sft_v0/plan.json)
- [启动脚本](training/sft/launch.sh) · [状态查询](training/sft/status.py) · [运行和恢复说明](training/sft/RUN_V0.md)
- [Epoch 1](outputs/training/baseline_01/sft_v0/epoch_1/) · [Epoch 2](outputs/training/baseline_01/sft_v0/epoch_2/) · [Epoch 3](outputs/training/baseline_01/sft_v0/epoch_3/) · [Best](outputs/training/baseline_01/sft_v0/best/) · [Final](outputs/training/baseline_01/sft_v0/final/) · [最新完整状态](outputs/training/baseline_01/sft_v0/latest.json)
- [试训练日志](outputs/training/baseline_01/sft_smoke.log) · [正式训练日志](outputs/training/baseline_01/sft_v0.log) · [逐步数据](outputs/training/baseline_01/sft_v0/metrics/steps.jsonl) · [分项验证](outputs/training/baseline_01/sft_v0/metrics/validation.jsonl) · [独立推理日志](outputs/training/baseline_01/comparison.log)
- 在子工程目录执行 `./training/sft/board.sh baseline_01 6006` 查看本地 TensorBoard。仅未完成的实验可用 `./training/sft/launch.sh baseline_01 --resume latest` 恢复。

现已具备 Phase 12.4.3 离线评估的模型、加载方式及数据基础。Phase 12.4.4 有可加载的适配器和既有仿真环境，仍需把适配器接入多轮策略后端，验证工具解析、观测同步及安全退出，再开始闭环评估。

## 训练曲线

![categories](outputs/training/baseline_01/sft_v0/reports/curves/categories.png)

![comparison](outputs/training/baseline_01/sft_v0/reports/curves/comparison.png)

![duration](outputs/training/baseline_01/sft_v0/reports/curves/duration.png)

![gpu_activity](outputs/training/baseline_01/sft_v0/reports/curves/gpu_activity.png)

![gpu_memory](outputs/training/baseline_01/sft_v0/reports/curves/gpu_memory.png)

![gradient_norm](outputs/training/baseline_01/sft_v0/reports/curves/gradient_norm.png)

![learning_rate](outputs/training/baseline_01/sft_v0/reports/curves/learning_rate.png)

![speed](outputs/training/baseline_01/sft_v0/reports/curves/speed.png)

![step_time](outputs/training/baseline_01/sft_v0/reports/curves/step_time.png)

![train_loss](outputs/training/baseline_01/sft_v0/reports/curves/train_loss.png)

![validation](outputs/training/baseline_01/sft_v0/reports/curves/validation.png)
