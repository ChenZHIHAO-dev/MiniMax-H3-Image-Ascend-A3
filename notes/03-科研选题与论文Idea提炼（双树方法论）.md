# 科研选题与论文 Idea 提炼：双树方法论

## 先区分工程贡献与研究贡献

工程 PR 解决真实维护问题，本身有价值。论文研究还需要提出可检验的问题，说明现有机制在哪些条件下失效，给出可迁移的新设计，并与相关工作做清晰区分。比赛成绩和复杂代码量不能代替创新性论证。

| 本次技巧 | 当前更合适的定位 | 可能进入研究的问题 |
|---|---|---|
| #1150 负移位边界修复、#12788 PNG metadata 修复 | 高价值正确性工程，通常不单独构成系统论文 | 如何构造跨后端、跨 shape 的自动化边界契约与故障定位工具 |
| memfd、POSIX SHM ring、ARM CRC32、Base64 分块 | 工程实现与平台适配 | 在多租户、CPU quota 和背压下，如何联合优化零拷贝、内存上限与尾延迟 |
| `fadvise`、有界 `pread`、pinned memory 分块 | OS/内存工程 | 如何依据页缓存压力、NFS 状态和加速器队列动态选择加载策略 |
| 精确 48/48/32 tile、NZ 预打包、scratch 复用 | 算子与布局调优 | 跨 shape、编译器和 SKU 的代价模型是否能自动选 tile/布局且守住端到端收益 |
| 固定时间步 AdaLN 折叠后 DP/SP 重选 | 有机会形成系统研究问题 | 如何在常量有效域、显存容量、请求并发和尾单 SLO 间动态切换拓扑 |
| 空间稀疏与跨步残差复用 | 近似推理方法 | 如何按感知质量预算和负载动态选择稀疏模式，并给出可解释质量边界 |

## Literature Tree：创新树

```text
Task：异构加速器上的 Transformer/DiT 推理
├── 1 类：单算子与数学映射
│   ├── exact attention / FlashAttention / 算子融合
│   ├── 低精度与数值误差控制
│   └── kernel 自动选择、tiling 与编译
├── 2 类：单模型执行系统
│   ├── 显存管理、卸载、KV/激活缓存
│   ├── graph capture、动态 shape、服务 batching
│   └── TP/DP/PP/SP 与通信重叠
├── 3 类：跨阶段、跨资源系统协同
│   ├── prefill/decode 或 TE/DiT/VAE 阶段资源解耦
│   ├── 请求调度与并行拓扑联合优化
│   ├── GPU/NPU/CPU/存储的在线放置与迁移
│   └── 质量约束下的近似计算和调度
└── 4 类：缝合与避坑区
    ├── 只组合现成 kernel 而无新决策/机制
    ├── 仅报告微基准，未验证端到端关键路径
    ├── 将不同 SKU、cache 状态、版本数据拼成因果结论
    └── 质量变化、首次成本或fallback 被隐藏
```

算子优化已经有大量成熟工作，单纯再做一个固定 shape 更快 kernel 很容易落入 1 类已充分探索区。更有空间的切口常在 2/3 类交界：运行环境与负载变化后，某个固定选择何时失效，系统如何识别并安全切换。该判断需要通过具体论文谱系和最新工作检索继续验证。

## Challenge–Insight Tree：从复盘现象到研究问题

```text
Challenge A：固定模型权重/激活把 HBM 顶满
└── Insight：先消除可证明的常量/冗余，再把释放的容量用于拓扑搜索

Challenge B：设备 SKU、功耗、L2 与编译能力改变局部最优
└── Insight：把硬件属性与软件流限拆开，测量实际路径并在线校准代价模型

Challenge C：长序列与空间/时间稀疏形成不规则尾块和负载差
└── Insight：以片上预算、有效工作量和质量约束联合选分块/稀疏形状

Challenge D：流水线重叠可能被带宽、功耗和 host queue 争用抵消
└── Insight：调度应优化阶段关键路径的暴露等待，而不是最大化“并发活动数”

Challenge E：cgroup/NFS/CPU quota 与加速器时间尺度错配
└── Insight：权重 I/O、页缓存和设备队列需要统一的内存与背压控制
```

## 候选研究提案

以下是可证伪的候选，不是新颖性已确认的论文主张。投稿前要做系统文献检索、代码基线复现和目标硬件验证。

### Idea 1：容量驱动的 DiT 并行拓扑切换

- **创新层级：** 2 类执行系统，向 3 类跨阶段调度延伸。
- **Challenge：** DiT 中固定时间步或条件分支带来可折叠计算，但释放显存后怎样选 TP、DP、SP、PP，受请求并发和尾单影响。
- **Insight：** 把可证明的模型常量、显存预算和服务队列一起输入拓扑决策。策略目标不是单纯最大吞吐，而是在 HBM 上限内同时优化吞吐与尾延迟。
- **系统草图：** 建立模型权重/临时量 byte ledger；计算常量折叠可释放空间；候选拓扑使用已校准的计算、通信与切换代价；请求到达/退出时以带滞回的策略切换 DP 副本、TP/SP 尾单模式。先做离线决策器，再做运行时。
- **与已有工作区别：** 并行策略和模型常量化都已有大量研究。潜在贡献必须落在“常量有效域和容量变化如何改变可行拓扑，并由请求级 SLO 决策”的系统协同，不应声称首次做 DP/SP 或 AdaLN 折叠。
- **最小验证：** 在一台多卡 GPU/NPU 上用开源 DiT，测试固定 TP、固定 DP、仅常量折叠、常量折叠+动态拓扑四臂；控制同一 prompt/seed，报告吞吐、P50/P95、HBM、切换开销和逐图质量。通过限制可用显存和扫并发制造可复现转折点。
- **失败判据：** 若常量释放量不改变可行拓扑，或切换成本高于节省，则研究主张不成立。

### Idea 2：跨 SKU 在线校准的加速器路由

- **创新层级：** 3 类系统协同。
- **Challenge：** 软件限核不能模拟真实 SKU 的频率、缓存和功耗；编译器与自动 router 可能读取物理属性而走错候选。
- **Insight：** 用低开销 device probes 与真实执行命中反馈校准每种候选，而不是只把设备静态型号当作性能特征。安全约束下允许路由回退。
- **系统草图：** 采样短 GEMM/attention/collective probes，读取频率、温度、功耗、L2/cache miss 或可获得计数器；建立 per-device performance surface；将 router 预测与实际 kernel 命中及在线时延残差结合，逐步更新策略。保留强制路径便于诊断。
- **与已有工作区别：** auto-tuning、performance modeling 和异构调度已有广泛工作。新颖性需聚焦于 accelerator 物理 SKU、power cap、软件流限和模型路由语义之间的校准与安全回退。
- **最小验证：** 同一代码在 9382、9362 或至少两类真实 GPU SKU 上，比较静态型号映射、软件限流估计和在线校准。将功耗稳态、冷/热 cache、并发分开做 ABBA；测预测误差、路由正确率及服务收益。
- **失败判据：** 如果静态 SKU 表已能同样准确，或 probe 本身扰动大于优化收益，在线机制不成立。

### Idea 3：质量预算约束下的时空稀疏执行

- **创新层级：** 1/2 类交界，若扩展到服务级动态预算则可达 3 类。
- **Challenge：** 空间块稀疏和跨步残差复用能明显缩短 DiT，却会产生结构性图像差异。固定 keep ratio 无法保证不同 prompt、分辨率、步数的质量。
- **Insight：** 把质量预算作为系统调度量，依据 prompt/latent/denoising step 的可观测指标分配稀疏额度，并在不确定时回退稠密路径。
- **系统草图：** 建立 dense 基线；候选块/步跳过策略；用低成本误差 proxy 预测全图质量变化；在线选择预算；保存逐图质量与置信度。先研究静态离线 controller，再考虑在线闭环。
- **与已有工作区别：** 稀疏 attention、token pruning、近似扩散已有大量研究。贡献应是跨步质量预算与系统级开销/调度的联合决策，不能只把 #12688 的固定 12.5% keep 重写成新算法。
- **最小验证：** 在开源图像 DiT 做多 prompt、多个 seed、分辨率和采样步数；对比固定稀疏率、固定跳步、质量预算控制。报告 CLIP/LPIPS/SSIM、逐图最差值、端到端时延及额外控制开销。
- **失败判据：** 若 proxy 与真实感知质量相关性不稳定，或达到质量预算时节省不足，则不值得进一步扩大。

### Idea 4：面向受限主机内存的权重流与异步执行联合调度

- **创新层级：** 2 类模型加载/卸载系统，可能向 3 类资源调度扩展。
- **Challenge：** `pread`、页缓存回收和 pinned staging 可能降低峰值却拉长加载；预取太积极会触发 cgroup reclaim/OOM，太保守会让设备空转。
- **Insight：** 基于消费速率、设备队列深度与内存水位的有界预取，统一控制文件 cache、匿名 staging 和 H2D ring，而不是单独优化某一 buffer。
- **系统草图：** per-shard 读取队列 + 有界 staging slots + 设备消费反馈；水位触发 pause/reclaim；冷启动与热启动使用不同策略；对无法 pin 的内存走 pageable fallback。记录每 shard bytes、读延迟、H2D、设备空闲和 cgroup事件。
- **与已有工作区别：** streaming model loading、ZeRO-Offload、FlexGen 等已有相关工作。需要明确新贡献是 cgroup/NFS 波动环境下 OS cache 与 accelerator backpressure 的联合控制，而非简单加一个 `fadvise`。
- **最小验证：** 用开源 7B/DiT 权重、可控本地盘和 NFS、限制 32/64 GiB cgroup；比较 eager load、串行加载、固定 ring 和自适应 ring。测 ready time、首请求、稳态吞吐、PSS/file cache、OOM 和输出一致性。
- **失败判据：** 若在真实慢盘/受限内存下仍没有稳定 Pareto 改善，研究主张不成立。

## 推荐的科研推进顺序

先对 Idea 1 和 Idea 4 做可运行原型与小规模 motivation 图，因为它们直接连接已记录的 HBM 拓扑、NFS/cgroup 和执行队列现象。Idea 2 需要多 SKU 设备支持。Idea 3 需要可靠的逐图质量评估与较大提示词/seed 集。每条路线在形成论文主张前都要与相邻领域工作逐项对照，并公开失败区间。

## 参考文献入口

- [FlashAttention](https://arxiv.org/abs/2205.14135)：exact attention 的 I/O-aware tiling。
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)：提高并行分工与减少 warp 间通信。
- [FlexGen](https://arxiv.org/abs/2303.06865)：GPU/CPU/Disk 层级模型状态放置与吞吐优化。
- [DistServe](https://arxiv.org/abs/2401.09670)：将 prefill 和 decode 的资源配置与服务目标分开优化。
- [ZeRO](https://arxiv.org/abs/1910.02054)：分布式训练状态切分，适合作为内存预算与分片思想的背景，不等同于推理系统。
