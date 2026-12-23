# SFT-V0 本地运行指南

从 Surgical-RUA-Harness 目录执行下列命令。训练只读本机 `.runtime/models/Qwen3-VL-8B-Instruct/` 和 `sft_dataset/sft_v2/`，使用已有 surgclear 环境、磁盘上的 Transformers 依赖与 CUDA 版 PyTorch。增量依赖清单为 [requirements_v0.txt](requirements_v0.txt)。训练、推理、日志与可视化全部本地运行。

## 查看本次运行

```bash
conda activate surgclear
cd /home/light/light/Surgical-RUA/Surgical-RUA-Harness
run=outputs/training/baseline_01
python training/sft/status.py
python training/sft/status.py --json
nvidia-smi
systemctl --user status surgical-rua-baseline_01
tail -F "$run"/sft_smoke.log "$run"/sft_v0.log
```

服务名与实验名对应。监督进程和实际工作进程的 PID 保存在 `process.json`。试训练第 50 步、正式训练开始及独立推理时会更换进程。用户级 systemd 服务不依赖当前终端，机器关机或用户会话服务停止后需要从已保存的检查点恢复。训练和验证按程序推进，终端退出不触发暂停。

[打开本地 TensorBoard](http://127.0.0.1:6006/)。若尚未启动，在子工程运行以下命令。已启动时直接打开页面。

```bash
./training/sft/board.sh baseline_01 6006
```

TensorBoard 仅绑定 127.0.0.1。训练标量每步写入，控制台每 10 步汇总。中间子集与完整验证使用不同的标签。需要局部快照时执行 `python -m training.sft.v0_reports baseline_01 live`，输出到各阶段的 `reports/curves/`。图上的 25 步移动均值按有效监督 token 加权。训练外的观察进程 `python training/sft/status.py baseline_01 --monitor` 每分钟追加设备数据至 `monitor.jsonl`，训练服务结束后自动退出。本次已用独立用户服务启动。

## 暂停与续训

```bash
python training/sft/status.py baseline_01 --stop
# 确认状态为 paused、服务停止后，选择最近的有效完整检查点
./training/sft/launch.sh baseline_01 --resume latest
```

也可在暂停后指定本实验当前阶段仍保留的完整检查点。下面的第 250 步只是路径示例。

```bash
./training/sft/launch.sh baseline_01 --resume "$PWD/outputs/training/baseline_01/sft_v0/checkpoints/step-00000250"
```

暂停通过本实验的 STOP 文件生效，当前更新、已到期的验证或生成完成后保存。不要直接向 GPU 上的其他进程发信号。加载前校验 SHA-256、配置、数据摘要和排列。恢复时核对所有 LoRA 张量、优化器状态、步数、下一步学习率与随机数状态。指定较旧检查点会把后续记录备份并将更新的检查点隔离到 archive，再从指定位置继续。突然断电时可能需要重算最近检查点后的部分。只加载本机可信检查点，完整状态含 PyTorch 序列化的 Python 对象。

检查失败时先看 `failure.json`、`supervisor.log` 和阶段内 `metrics/errors.jsonl`。数值异常不跳过样本。若错误发生在累积过程中且更新尚未开始，程序尝试恢复该组开始前的随机状态并保存前一个完整步骤。若优化器已经开始写入，使用先前有效检查点。完成训练但独立推理或报告失败时，修复后使用相同的恢复命令，已完成阶段由 summary.json 标识。

## 复现实验

本次实际启动命令为 `./training/sft/launch.sh baseline_01`，预检已提前通过 `python -m training.sft.v0_data baseline_01` 执行。另开复现实验须使用新的实验名。启动脚本自动选择 surgclear 的 Python，也可用 RUA_PYTHON 指定解释器。启动锁避免多个实验争用 GPU，已完成目录拒绝重新训练。

1. 自动核对原始基座、数据、图像、工具定义、场景划分及掩码，详见 `preflight.json` 和 `mask_examples.json`。旧数据、独立测试场景均不参与。
2. [试训练配置](configs/sft_smoke.yaml) 继承 [正式配置](configs/sft_v0.yaml)。800 个训练窗口构成 100 次更新。第 50 步真实退出再加载，两个检查点均含优化器与随机状态。只有所有核验通过才写 `sft_smoke/pass.json`。
3. 正式阶段重新加载基座并按种子 42 初始化。每轮自然分布打乱 8,795 条，监督最后一次 Assistant 决策，按组内有效标签总数累积。每轮 1,100 次更新，最后一组 3 条。中间固定验证 125 条，每轮末完整验证 2,242 条。每轮生成同一批 25 例，含结束状态及双图样本，属于定性检查。
4. 在正式首步额外保存一次，之后每 250 步、每轮结束及主动暂停时保存。最新 3 个完整状态滚动保留。三个轮末适配器、Best 和 Final 单列保存。Best 只按全量验证 Loss 选择。
5. 独立进程先在原始 NF4 基座上生成，再挂载 Best 并核对所有 504 个张量。两组均使用相同验证前缀，模型只接收历史和图像。工具结果在生成后与专家动作对比。对照页为 `sft_v0/examples/comparison.html`，不访问外部服务。训练结束后自动生成 PHASE12_4.md，独立推理和全部报告通过后才写 `done.json`。

CPU 回归检查使用 `python -m unittest -v tests.test_v0`。训练进度、样本用量、验证分母和原始数值均以 `metrics/` 中的文件为准。脚本不运行离线全量决策或 MuJoCo 闭环评估。
