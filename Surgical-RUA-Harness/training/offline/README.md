# Phase 12.4.3 离线决策评估

从 Surgical-RUA-Harness 目录执行。本次固定评估本地训练实验 `outputs/training/baseline_01/sft_v0` 的 Qwen3-VL-8B-Instruct 原始 NF4 基座及三个轮末 LoRA。四次分别加载基座，逐张量核验适配器。权重冻结，模型仅使用 sft_v2 公开历史。分析阶段读取对应的专家轨迹和训练产物，不调用机器人或仿真工具。

## 运行与恢复

```bash
conda activate surgclear
./training/offline/sequence.sh
python training/offline/status.py
tail -F outputs/offline/v0_02/run.log
```

队列服务为 `surgical-rua-offline-sequence`。顺序为 repro、full、vision、probes，先逐条复现原 25 例，全部 100 个哈希相同后才允许全量推理。也可对单一阶段执行 `./training/offline/launch.sh repro` 等。完整队列以各阶段完成标志为准，跳过已存结果。随附验收测试读取已完成的输出。

推理用户服务名为 `surgical-rua-offline-v0`。服务与训练共用 GPU 锁。每条完整结果写入 JSONL，停止请求在当前样本写完后处理。若需主动暂停，在输出目录创建 STOP 文件。进程停止后将该文件移开，再用同一启动命令继续。启动会重新核对源文件、权重、数据、配置和已完成的样本顺序。完整行保留，断电产生的不完整尾行会先备份。已完成的目录会直接返回。结果目录指定在 protocol.py。

在子工程目录运行 `touch outputs/offline/v0_02/STOP` 请求暂停。确认推理和队列服务均已退出后，运行 `mv outputs/offline/v0_02/STOP outputs/offline/v0_02/STOP.saved.$(date +%s)`，再运行 `./training/offline/sequence.sh` 即可。每条缓存键包含协议摘要、模型、任务、条件、样本 ID 和实际输入，摘要绑定数据及各 Adapter、模板、环境版本和推理代码。仅加载本机已核验文件。之前中断的 v0_01 保留在旧目录，本次完全独立。

原始计算完成后，以下命令重新生成本次派生统计、图表和附录，不重新推理。

```bash
python -m training.offline.extra
python -m training.offline.report
python -m training.offline.spatial_report
python -m training.offline.vision_report
python -m unittest -v tests.test_offline tests.test_phase1243 tests.test_offline_outputs tests.test_offline_viewer
xdg-open outputs/offline/v0_02/report.html
```

## 统计口径

- 主比较为 20 个验证场景的 2,242 个既有窗口。每个模型独立完成全部窗口，始终以给定专家历史作为输入。保留原始相机帧和 14 个工具定义，生成时删除最后一条专家消息，检查生成前缀长度与已审核的标签边界一致。单样本贪心解码，最多 220 个新 token，禁用采样。所有原始输出均保留。验证集中 get_robot_state 没有正例。
- 以专家下一步为参考，沿用训练检查的 compare_action。工具命中要求输出可解析、工具与参数通过 Harness schema 且名称正确，结束判断作为 finish 单列。另计仅名称命中。完全符合使用键集合和 JSON 值匹配，结束仅比较 status。宽容差计分允许位置或位移的三维欧氏误差不超过 1 mm，四元数允许整体反号且欧氏距离不超过 0.01，时间容差 0.02 s，速度容差 0.001 m/s，强度容差 0.001。这里的阈值仅用于比较参考动作。
- 参考运动为 move_to_pose 和 move_relative。通过已有的世界系 TCP 观测统一为终点坐标。明确换算任务优先读取题面给出的高精度 TCP，并交叉检查与最近实测值相符。省略姿态表示保持，角度误差使用归一化四元数内积绝对值的反余弦乘二。独立报告位置与姿态同时达到 1 mm 和 1° 的比例。方向相反但等价的四元数不扣分。
- 位置达标率以全部参考运动为分母，即使工具名称不同但能得到相同终点，也可计位置达标。无有效运动的条目计未达标，且不填充虚构毫米数。误差均值、分位数和角度仅在两边均有合法运动时计算，另报同名工具误差。若预测参数与相反表示的参考向量距离不超过 1 mm，而按生成工具解释后终点误差超过 1 mm，记录为疑似绝对与相对参数混用。
- 210 条坐标换算与同场景同一步的 210 条常规运动配对。二者共用来源，不能当作独立实验。置信区间按验证场景整簇有放回抽样 10,000 次，四个模型配对，按抽中样本数加权，取 2.5% 和 97.5% 分位点。仅作描述性比较。
- 匹配训练诊断按类别、参考工具、参数键、图片数分层，按固定种子 12403 从训练集无放回选出 2,242 条，类别构成与验证集一致。仅 510 条运动参与额外自由生成。两组所有样本另做教师强制计算，在当前 Assistant 标签上按有效 token 加权。坐标字段和四元数字段按 JSON 数组内部字符与 token 的重叠归类，余项含格式、其他参数和结束标记。各部分损失和除以总标签数得到对总损失的贡献。教师强制输入不用于任何自由生成。
- 本次不使用独立测试场景。训练诊断、验证评分和模型选择均不能替代闭环任务结果。

## 文件

`outputs/offline/v0_02/` 含 manifest.json、逐模型原始预测与标签损失、summary.json、decisions.csv、motions.csv、tools.csv、loss.csv、cases.json、charts/ 及可直接在本机打开的 report.html。CSV 内误差的长度单位为 mm，角度单位为度，空值表示不适用，布尔值按参考样本逐条记录。原始输入由 manifest.json 的 ID 对应到未改变的 sft_v2 JSONL。


## 附加对照

- A–F 在每个场景、每个类别固定选择两条有图且能够缩减历史的样本。A 复用同一前缀重新推理并核验 token，B 去图，C 使用同张数的其他验证场景图片，D 压缩历史，E 去除检测与定位的结构化结果，F 交换最后一对相邻的只读状态查询。条件、图像来源和哈希见 vision_manifest.json。
- 三种不存在于真实验证标签中的错误使用单独的反事实提示，每种每模型 20 条，不在主成绩中混算。评分范围预先定义于 probes.py。无退出示范的类别报告无覆盖。所有推理仅输入公开反馈。
- 控制器中世界坐标轴的相对加法、姿态顺序与单位由源码确认。geometry.py 将模型输出与记录在专家轨迹的同帧可见样点对齐。除终点、法向和切向误差外，还单独核查所有预测运动的轴对齐工作空间边界。没有执行 IK、控制器或物理仿真。
- extra.py 生成完整 all_results.json 和 CSV，report.py 将图表、相机图像和实际历史嵌入 report.html，使用浏览器直接打开，无需联网。主报告 PHASE12_4_3.md 另行保留研究判断。
