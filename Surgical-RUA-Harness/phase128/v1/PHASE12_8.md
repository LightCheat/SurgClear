# Phase 12.8　冻结 R1 的长时序决策和自主终止

本次运行标识为 `20261222T040921Z-r1`。直接打开[交互报告](../../outputs/phase12_8/v1/20261222T040921Z-r1/viewer/index.html)，或阅读[完整中文报告](../../outputs/phase12_8/v1/20261222T040921Z-r1/PHASE12_8.md)。[交付验收](../../outputs/phase12_8/v1/20261222T040921Z-r1/review/final.json)包含全流程用时、测试、回放和链接核对记录。

原 R1、状态反馈、组合工具、进展记忆和联合组分别严格完成 15、6、5、21、0 场，每组 30 场。建议保留进展记忆做后续复验，暂不采用联合组。结果仅适用于这批已分析过的静态仿真开发场景。

## 运行

以下各行独立使用。打开报告无需启动服务。请在原工程内保留相对路径，尤其是历史 A 的原始图像。

```bash
cd /home/light/light/Surgical-RUA/Surgical-RUA-Harness
./phase128/v1/run.sh run
./phase128/v1/run.sh status
./phase128/v1/run.sh pause
./phase128/v1/run.sh resume
./phase128/v1/run.sh check D 12630002
./phase128/v1/run.sh check A 12630002
./phase128/v1/run.sh test
./phase128/v1/run.sh report
xdg-open outputs/phase12_8/v1/20261222T040921Z-r1/viewer/index.html
```

- `run` 是完整执行入口。对这次已完成的运行，会验证缓存和重建报告，不重复进行相同的模型推理。只查看结果可使用 `status` 或直接打开报告。
- `pause` 仅用于运行中的队列，在安全点暂停。`resume` 核对有效提交后续跑。切勿删除模型、原始场次或共享锁。
- `check` 核验单个场景的指纹、事件、回放并复算指标。`report` 从已验证的落盘数据重新生成分析。现场数据与历史 A 使用[逐场索引](../../outputs/phase12_8/v1/20261222T040921Z-r1/index.csv)关联。
- 代码使用原工程的 surgclear 环境、离线依赖和本地权重。执行协议及开关见 [CONTRACT.md](CONTRACT.md) 与 [protocol.json](../../outputs/phase12_8/v1/20261222T040921Z-r1/protocol.json)。采集时冻结的指纹见 [manifest.json](../../outputs/phase12_8/v1/20261222T040921Z-r1/manifest.json)。

## 复核

在同一目录下，以下两条命令依次按旧评分器复算全部事件、核验页面和生成交付验收记录。第二条仅在队列退出、共享锁可用时执行。首次交付记录保留，之后的复核另存文件。

```bash
export PYTHONPATH="$PWD/.runtime/sft:$PWD/.runtime/training" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$HOME/miniconda3/envs/surgclear/bin/python" -m phase128.v1.crosscheck
"$HOME/miniconda3/envs/surgclear/bin/python" -m phase128.v1.acceptance
```

[原始记录映射和公开信息约束](CONTRACT.md) · [基线核验](baseline.py) · [状态](state.py) · [组合](composites.py) · [记忆](memory.py) · [执行](execution.py) · [统计](metrics.py) · [报告](report.py) · [独立复算](crosscheck.py)
