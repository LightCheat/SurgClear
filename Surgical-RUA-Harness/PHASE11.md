# Phase 11 · Zero-shot RUA

[交互式配对报告](outputs/zero_shot/local_100/index.html) · [统计与失败分析](outputs/zero_shot/local_100/report.md) · [逐回合数据](outputs/zero_shot/local_100/paired.csv) · [回放校验](outputs/zero_shot/local_100/replay_checks.json) · [测试日志](outputs/zero_shot/tests.log)

本阶段只在 MuJoCo 内评估预训练模型的自主工具调用，冻结现有血液分割网络和 VLM。无专家示例、无在线训练、无硬件控制。模型通过 3 个感知工具和 11 个控制工具自行决策。

## 快速查看

在工程根目录运行。报告为本地 HTML，依赖数据目录中的图像。选择回合后，可切换对比指标、筛选误报或受保护场景、逐轮查看模型实际收到的图像和执行反馈。

```bash
conda activate surgclear
cd Surgical-RUA-Harness
xdg-open outputs/zero_shot/local_100/index.html
xdg-open outputs/zero_shot/demo/episode_000030.mp4
```

- [成功回合 30](outputs/zero_shot/demo/episode_000030.mp4) 的种子为 12029。模型完成了定位、移动、开泵、等待、关泵和撤离。
- [保护后恢复回合 1](outputs/zero_shot/demo/episode_000001.mp4) 的种子为 12000。绝对运动遇到间隙限制后，模型尝试相对移动，实际清除率为 97.68%。这是本批只有模型达标、视觉专家未达标的场景。
- [误报完成回合 4](outputs/zero_shot/demo/episode_000004.mp4) 的种子为 12003。姿态请求被拒绝，模型随后横向移动并开泵，实际吸走量为零，最终仍宣称完成。
- [独立单次运行](outputs/zero_shot/local_12025.mp4) 使用种子 12025，模型报告无法继续。此单次运行没有加入配对统计。视频末帧的 U-Net 核验由回放端生成，不会反馈给模型。

## 实验结果

以同一套 TissueLab 组织和同一固定相机，按种子 12000 至 12099 一对一配对。每个种子在三组使用的初始配置、三角面位置、血量、输运开关、时长与工作空间检查一致。各回合 75 秒仿真上限，静态积血，吸引按接近距离、遮挡和流量预算从液膜扣量。独立成功标准为实际吸走至少 90%、液量守恒、无执行保护停机、关泵且安全撤离。模型若需要宿主代为关泵或撤离则不计自主成功。模型策略只读公开反馈，评价器独立读取仿真真值。

| 指标 | 视觉专家 | Oracle 专家 | 本地 Qwen3-VL-8B |
| --- | ---: | ---: | ---: |
| 成功率 | 79% | 85% | 3% |
| 平均实际清除率 | 90.15% | 93.20% | 4.06% |
| 固定视角可见面积平均减少率 | 91.79% | 91.79% | 4.25% |
| 触发保护的回合比例 | 41% | 27% | 98% |
| 保护后恢复运动的事件比例 | 70.79% | 66.67% | 39.00% |
| 触发保护后最终达标的回合比例 | 48.78% | 44.44% | 1.02% |
| 每回合执行工具次数 | 133.42 | 107.69 | 9.73 |
| 实际运行时间均值 | 11.45 s | 8.66 s | 16.44 s |

模型共进行了 1,084 轮推理，提交 984 个工具请求，11 个在进入 Harness 前被拦截。实际执行 973 次，采集 105 帧。全部 100 条轨迹通过物理回放和记录一致性检查。模型输出共 38,319 token，输入共 3,830,445 token，包含服务报告的前缀缓存。平均每回合推理耗时 15.38 秒，仿真时间 2.06 秒。计时覆盖推理服务队列，机器并发情况影响实际速度。

**失败原因**　100 个场景中模型均成功获取图像并定位至少一个目标，44 个场景完成过普通位姿移动，46 个场景在泵开启时推进过仿真，92 个场景没有吸走任何液体。15 个场景出现相对位移与上一定位的绝对坐标逐轴差值小于 0.1 mm 的情况，标记为疑似坐标混用。只有 3 个场景在最后一次开泵后重新检测。48 次完成声明中 45 次未达标。较少的工具调用主要伴随提前终止，未体现更高的清理效率。

**口径**　98 个回合触发运动保护，其中碰撞风险反馈 3 次，已接受的状态没有发生碰撞。连续保护拒绝合并为一段事件。其后至少一次普通位姿或相对移动执行成功视为恢复运动，不包含撤离、专家返回观测位或反复查询状态。另统计发生过保护的回合中最终物理达标的比例。安全拒绝与参数非法分开记。视觉专家成功而模型未成功的有 77 个，模型单独成功 1 个，两组都成功 2 个，两组都未成功 20 个。

[5 场景调试](outputs/zero_shot/local_5/index.html) 和 [20 场景初测](outputs/zero_shot/local_20/index.html) 都是正式 100 个场景的前缀。同一配置复用已完成记录，不能合计为 125 个独立样本。正式批次前曾用种子 12025 试通接口，并澄清提示词中表面坐标、保护拒绝和完成证据的含义，预跑路径为 `rua_dataset/pilot/`。正式 5、20、100 组使用同一套提示词和工具定义。这 100 个场景属于开发集，不能据此评估临床场景或独立泛化。另有 [100 个未执行的保留场景](rua_dataset/holdout/manifest.json)，种子为 810000 至 810099，仅保存物化配置和哈希，组织几何仍相同。

## 复现实验

本机已在 `.runtime/` 安装 [Qwen 官方 Qwen3-VL-8B-Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) 的 Q4_K_M 语言权重与 F16 视觉投影，以及编译好的 [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/docs/multimodal.md) v1.1.1 CUDA 推理服务。默认仅绑定本机 127.0.0.1 的 18171 端口，命令结束时关闭自行启动的服务。使用 4 个服务槽，每槽上下文 12,288，温度 0。批处理、缓存和不同硬件仍可能导致模型输出差异。

```bash
# 单个场景和物理回放
python main.py rua --backend local --seed 12025 --video
python main.py replay rua_dataset/zero_shot/episode_000001 --video

# 新实验按 5 → 20 → 100 扩大，统一使用新的目录
python main.py rua-benchmark --backend local --episodes 5 --workers 4 --data rua_dataset/run2 --output outputs/run2
python main.py rua-benchmark --backend local --episodes 20 --workers 4 --data rua_dataset/run2 --output outputs/run2
python main.py rua-benchmark --backend local --episodes 100 --workers 4 --data rua_dataset/run2 --output outputs/run2

# 现有数据的检查、报告和全量物理回放
python main.py audit --data rua_dataset/benchmark_local --output outputs/zero_shot/local_100
python main.py rua-report --episodes 100
python main.py replay rua_dataset/benchmark_local --all --workers 3 --output outputs/zero_shot/local_100
python main.py rua-holdout
MUJOCO_GL=egl OMP_NUM_THREADS=4 python -m unittest discover -s tests -v
```

无参数的 `rua-benchmark` 默认指向已有本地 100 回合。采集记录按配置和场景指纹复用。再次推理请更换 `--data`，同时更换 `--output` 可避免覆盖报告。若同配置运行意外中断，确认旧进程已结束后重复原命令，未完成回合会移至 `interrupted/` 备查。回放按记录顺序重新运行 U-Net 与控制器，不再次调用 VLM。仅在未修改输入且批量回放意外中断时用 `--resume`。本机 22 GiB 内存下四进程会使用交换空间，内存紧张时建议 1–2 个进程。

环境迁移时需要组织、U-Net 权重、专家基线和两个项目的仿真依赖。在 Ubuntu、Python 3.12、CUDA 13 开发工具链和 RTX 3090 下，可执行 `python -m pip install -r requirements.txt` 和 `bash rua_agent/build_local.sh` 安装本地运行时，需具备 CMake、Ninja、C++ 编译器及 nvcc。下载脚本支持分段续传和 SHA-256 检查。可通过 `CUDAToolkit_ROOT` 和 `CUDA_ARCHITECTURES` 指定其他工具链路径和架构。已有本机兼容服务时传 `--local-url http://127.0.0.1:18171/v1 --model qwen3-vl-8b`，模型服务须支持多模态 Chat Completions 和函数调用。

### 可选远程对照

本轮按要求未调用远程模型，API 后端仅通过离线请求协议测试。可选 [OpenAI GPT-5.4](https://developers.openai.com/api/docs/models/gpt-5.4) 对照使用 [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) 及同一套工具定义。显式执行以下命令会把模型可见的仿真 RGB、历史反馈和工具定义发送给服务并产生 API 费用。密钥从 `OPENAI_API_KEY` 或本目录 Git 忽略的 `.env` 读取，不写入实验记录。

```bash
python main.py rua --backend api --seed 12025 --data rua_dataset/api_one --video
python main.py rua-benchmark --backend api --episodes 5 --workers 1
```

## 代码和记录边界

- [后端接口](rua_agent/backends/base.py) 接收消息、函数定义和当前有效图片。[提示词](rua_agent/prompts/system_prompt.txt) 不指定目标排序、距离、吸引时长或专家动作序列。模型可输出一个工具请求，或用 `completed`、`unable` 结束。每轮最多一个函数，推理期间仿真暂停。
- [工具执行](rua_agent/tool_executor.py) 校验白名单、参数、类型、单位约束、四元数和帧依赖。保留底层 IK、碰撞和速度检查。可见像素没有明显下降时提供 `NO_SUCTION_PROGRESS` 提示，此判断不能替代体积评价。动作无效会得到错误反馈。没有自动计算吸引姿态、自动开泵或重试算法。
- [多轮循环](rua_agent/agent_loop.py) 默认最多 32 轮，保留最近最多 24 组完整消息和有限公开摘要。图像在状态变化后撤出上下文。连续三轮无效输出、四次相同无变化的交互或超过时间预算会结束。[保护机制](rua_agent/safety_monitor.py) 在异常退出时关泵，必要时尝试安全撤离，实际运动触发保护时停止继续移动。兜底动作独立标记，不计入模型自主成功。
- [模型轨迹目录](rua_dataset/benchmark_local/) 内每个回合的 `request_config.json` 保存工具与提示词，`interactions.jsonl` 记录实际历史、帧路径、可见模型输出、结构化反馈、token 和延迟。图像按相对路径引用。未进入 Harness 的请求保留在交互日志中。`trajectory.jsonl` 仅保存实际执行的调用和反馈。
- 真实体积、精确吸走量、Oracle 数据和仿真评价不作为模型输入。`scenario.yaml`、`evaluation.jsonl`、`metrics.json` 属于宿主。模型运行期间不读取专家动作。正式比较在回合结束后进行。[审计程序](benchmark/audit.py) 比对模型请求、工具记录、有效帧和 token。零样本轨迹不进入专家示范导出。本阶段未开展 SFT 或强化学习。
- `rua_dataset/`、`.runtime/`、`expert_dataset/`、`outputs/` 和 `checkpoints/` 均由 Git 忽略。复制报告时需保留其引用的图像与轨迹目录。
