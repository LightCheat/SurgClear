# Phase 12.8.1 v1
H=/home/light/light/Surgical-RUA/Surgical-RUA-Harness
P=outputs/phase12_8/v1/20261222T040921Z-r1
O=outputs/phase12_8_1/v1/20261222T121814Z
只读旧工程，禁止触碰封存集。子任务仅 CPU、禁递归派工。主控独占 GPU。
common.py 提供 Path ROOT,HERE,OUT,P 和 load,lines,save,sha,require,sig。A D D1 D2。分支 O/branch/组/seed，新场 O/fresh/组/seed。完整逻辑轨迹同 phase128/v1/execution.py 的 decisions、interactions（单原子）、trajectory、post、evaluation、score、metrics、replay。前缀重演与后缀单列。
1 signals.py notes.py tests/test_signal*。Tracker.update(event) 输入为 v128 单条公开事件，按调用计数，首次触发 .k (None/int), .kind (R/L7)。Tracker.render(group, requests_left, rounds_left) 返回文本，.snapshot() 返回可序列化来源。
2 identity.py fork.py tests/test_fork*。verify_history()核验原 D。按主控集成的执行循环提供 prefix 读取、重演逐步核验、snapshot 及分支比对，先协商 API。
3 metrics.py audit.py tests/test_audit*。history()独立复算和触发。audit_case(path,group,k)独立评分审核、泄漏、回放，用字典返回。统计指标接口先沟通。
各自保存独立结果到 O/agent1、agent2、agent3。先报接口和 UTC 时间。
