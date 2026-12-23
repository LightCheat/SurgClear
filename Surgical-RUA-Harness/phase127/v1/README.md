# Phase 12.7 · CPU 离线工具

在 Harness 根目录运行。依赖 Linux 的 flock、fork、nice、timeout、ionice 和系统 Python 3.10+ 标准库。程序只读取指定的 12.7 副本。仅 snapshot 会读取预定义的 12.5 四个历史文件，每次独占新建一个运行目录。所有诊断都离线完成，不访问活动流水线、真实设备或网络。

## 直接查看本轮结果

```bash
cd /home/light/light/Surgical-RUA/Surgical-RUA-Harness
RID=20261221T144614Z-24fc61b8
RUN="$PWD/outputs/phase12_7/v1/$RID"
cat "$RUN/PHASE12_7.md"
cat "$RUN/eta_backtest.csv"
```

本次报告明确记录了初始预检的隔离偏差。tests.log 保留首次错误和修复后结果，commands.log 每行是一个 JSON 对象，包含验收命令、UTC、耗时、退出码和日志位置。delivery.json 是报告生成后的最终核查。合成验证的证据边界见 [REVIEW.md](REVIEW.md)，接口见 [CONTRACT.md](CONTRACT.md)。

## 低优先级离线运行

下列函数仅影响所执行的命令。在上一段所在 shell 中执行。TMPDIR 固定为已创建的本次私有目录。无 ionice 的系统可省略该项。先检查可用内存、可用磁盘、输出大小，低于 4 GiB 内存或 10 GiB 磁盘、存在明显压力时停止运行。只在私有目录运行，不允许其他程序同时改写路径。

```bash
phase127_offline() {
    env CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void \
        PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH='' \
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        TMPDIR="$RUN/tmp" nice -n 15 ionice -c 3 timeout 60s \
        /usr/bin/python3 -B -S "$@"
}
phase127_offline -m phase127.v1 --help
phase127_offline -m unittest discover -s phase127/v1/tests -v
phase127_offline -m phase127.v1 queue-demo --run-id "$RID"
phase127_offline -m phase127.v1 analyze --run-id "$RID"
phase127_offline -m phase127.v1 progress --run-id "$RID" --as-of-s 1797645218.883809
phase127_offline -m phase127.v1 progress --run-id "$RID" --sample synthetic --as-of-s 13
phase127_offline -m phase127.v1 backtest --run-id "$RID"
phase127_offline -m phase127.v1 report --run-id "$RID"
```

## 重跑与参数

- 只想查看请使用 cat。CLI 每次都写新子目录，首份同时发布到运行根目录，后续命令输出 path 指向带随机后缀的新目录。不会覆盖首份。报告以运行根目录首份为准，重复调用不替换此前报告。希望独立重算时先运行下方命令。新运行没有本轮的人工派工和隔离记录，报告相应项显示未验证。
- `snapshot` 仅限已完结的历史资料。它检查普通文件、链接、每个输入 2 MiB 上限，再写清单及副本。缺失时保留 errors，仍可做合成测试和模拟队列。不要把 CSV 的 path 当成文件参数。
- `--run-id` 仅接受形如 20261221T144614Z-24fc61b8 的运行标识，无外部路径参数。分析前复核清单。合成样例用 `--sample synthetic`，默认 history。截止秒 `--as-of-s` 非负、有限、含等号，历史用 Unix 秒，模拟用相对秒，缺省取最后事件。未知值用 null，CSV 空字段与 JSON 的原因或有效分母配套。预测采用按组近期 10 场的中位数，少于 3 场回退全局，未观测完成或明确缓存证据时只给下界。
- `queue-demo` 固定计算、两种串行调度顺序、虚拟秒和两个实际文件锁竞争者。故意保留 mock 损坏文件、半写入样本和凭据，属于故障验证。恢复只在同一独占 demo 内进行，CLI 再次运行会另建目录。
- `report` 输出 UTF-8 Markdown 和 JSON，个别证据缺失会明示。退出码 0 表示命令成功（验收分项见 statuses），1 表示路径、数据或处理异常，2 表示参数错误。外部 timeout 超时返回 124。不要把合成进度解释为实机进度。

```bash
phase127_offline -m phase127.v1 snapshot
```

使用打印的 run_id 更新 RID 和 RUN，再按顺序执行上述命令。不要在首次目录内手工替换输入或产物。输出分为 tmp（临时测试）、validation（本轮验收日志）、queue_demo（故障与锁）、history（统计及回测）、demos（单次进度）和 reports（报告）。不启用任何监听或后台服务。
