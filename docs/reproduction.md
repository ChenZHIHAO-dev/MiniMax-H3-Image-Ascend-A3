# 实际入口与资源档位

在 A3 双芯镜像的仓库根使用 `bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image`。不要把 `scripts/diagnose/release_worker.py` 当独立服务入口。入口会准备隔离引擎并连接这些诊断/优化模块。先检查健康与模型别名，再运行 README 的 smoke 或 C5 客户端。

`tools/bench_concurrent.py` 来自对称 B-final 证据归档，未改请求和计时逻辑。默认轮流使用两份 `examples/zh4k-*.json`，保留 extra 参数，并按队列序号确定种子。一次预热与正式请求阶段分开。计时覆盖响应体读取、JSON/Base64、PNG MD5 与可选写图；正式结果为完整 15 图墙钟。脚本中的 `projected_score` 为估算，不写为官方分数。

| 条件 | A | B | C |
|---|---|---|---|
| 实测物理芯片 | 双 Ascend910_9382 | 相同 | 相同 |
| 实际计算流 AIC/AIV | 24/48 | 20/40 | 20/40 |
| 服务 CPU 亲和性 | 0–7 | 0–7 | 0–1 |
| 额外内存 holder | 无 | 64 GiB | 80 GiB |
| cgroup 内存硬限额 | 128 GiB | 128 GiB | 128 GiB |
| 客户端 | C5，预热 1，正式 15 | 相同 | 相同 |

表中的 CPU ID 属于原实测环境，复现机需选择等价的可用 CPU 集合。额外 holder 必须与服务、客户端分配不同 CPU，记录实际 RSS。服务 CPU 亲和性、CFS quota 和 holder 是独立条件；不能只用线程数模拟两核亲和性。cgroup 限额和权限由运行环境提供，不应在共享环境中随意修改。

B/C 使用 `evidence/symmetric-profiles/flow-limit-lab.patch` 对正式 worker 的安装流与每次 DiT forward 流设置并核对限制。该补丁是测量适配，默认源码不包含它。仅在独立实验副本应用，设置 `LAB_CAP=20` 后检查双 rank 的 `LAB136 phase=install/dit caps=(20,40)` 记录。A 设置 `LAB_CAP=24`，检查 `(24,48)`。补丁只限制流，物理身份仍为 9382。默认 `H3_AGMM218=auto` 根据物理身份选路径，所以 B/C 的整个测量配置还须核对历史运行控制参数；不将该补丁单独视为完整复现全部环境的脚本。

不同档位的完整资源、实际选项、启动时间、请求哈希与原件 SHA-256 已保留于对称档位 JSON。历史基线 `a778d66` 与最终 `17fb518` 的对照需要分别准备对应版本；本发布仓当前源码只绑定最终版，不以关闭若干开关冒充历史基线。英文 10 题质量轮另有固定提示词/种子与串行协议，不能用两题 C5 客户端代替。

本地验证命令（无需 NPU）：

```bash
python3 -m unittest discover -s tests -p test_prepare_release_engine.py -v
```

CPU 静态和准备引擎单测可检查发布完整性；设备数值、质量与吞吐应在完整依赖和正确权重的 NPU 环境重新验证。
