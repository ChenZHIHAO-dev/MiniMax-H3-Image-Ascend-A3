# 从 MiniMax-H3 到一类 Transformer 与视频 DiT

## 抽象原则

MiniMax-H3 是一个具体负载，包含文本编码、DiT 去噪、VAE 解码与图像输出。可以迁移的是瓶颈识别方法和系统机制，不能直接迁移其时间、形状阈值、parallel degree 或质量结论。图像 DiT 到视频 DiT 后，token 数、时空局部性、缓存生命周期和输出带宽都会变。LLM 还存在逐 token decode 与 KV cache 的区别。

## 迁移时先对齐语义

rank 是一个参与分布式执行的进程编号，并不总与一张整卡对应；本项目把 rank 与 Die 映射同时记录。halo 指分块边界计算所需的相邻区域数据，视频时空切块会因此增加复制和同步。

LLM 的 prefill 一次处理提示词并建立 KV cache，decode 利用缓存逐 token 生成。TTFT 是首 token 延迟，TPOT 是后续每 token 时间，SLO 是服务承诺的延迟或吞吐目标。GQA 让多组 query head 共享较少 KV head，MQA 只共享一组；它们改变 KV 常驻量、访存与通信形状。

Ascend Cube/Vector 与 GPU Tensor Core/SIMT 的职责可类比，UB 与 shared memory 都用于片上复用；具体容量、数据搬运、同步及功耗没有一一等价关系。HCCL 与 NCCL 对应集合通信语义，SDMA/SIO 与 CUDA IPC/P2P 对应搬运机制。迁移先保持公式、布局与生命周期合同，再重测映射和调度。

## 五类共性规律

### 1. 显存预算会改变并行拓扑

大模型权重和中间态能否常驻，决定 TP、DP、PP、SP、offload 的可行组合。并行方式不是单纯比较通信次数。先精确计算每 rank 的权重、激活、临时 workspace、通信缓冲和模型常量，再验证哪种方案可驻留。冠军 #10456 的 AdaLN 常量预计算报告释放约 25.9 GiB/Die，意义在于扩大了可选拓扑，而不仅是少算一次投影。

在高分辨率图像 DiT 中，可将请求级独立副本与单尾请求的空间并行结合。在视频 DiT 中，按时空块切分前要考虑帧间 attention 和跨块 halo。在 LLM 中，权重、KV cache 和 batch size 共同决定 TP/DP/PP 的选择。可借鉴 ZeRO 对分布式模型状态切分的内存预算思想，但 ZeRO 原本面向训练状态，推理的 KV/cache 与请求调度需另建模型。

### 2. 长序列性能看 I/O 与局部性，也看负载均衡

FlashAttention 的核心思路是把 attention 分块，使中间矩阵尽量留在片上 SRAM/高速存储，减少 HBM 读写。它是精确 attention 的 I/O-aware 设计，不等于“稀疏越多越快”。长序列下一个 tile 的形状要同时满足片上容量、并行度和尾块效率。

获奖 PR 中 #11783 的 48/48/32 分块减少重复加载与 padding，#12369 则只在满足条件时删除无效 query。迁移到图像/视频 DiT 时，空间或时空稀疏必须验证相邻区域依赖和输出质量。LLM 可对长 prompt/图像 token 测试 query/key 长度不等、GQA 分组及 tail tile。整块丢弃属于近似计算，应把速度与质量一起作为约束。

### 3. 跨步与跨请求复用需要显式一致性契约

缓存的价值来自重复使用昂贵的中间结果，代价是标识、版本和生命周期管理。#12370 以版本和 shape 管理 RoPE 解包结果；#12713 复用前一步残差则改变计算，是近似而非普通缓存。二者需要不同的正确性合同。

图像/视频 DiT 可缓存固定时间步、静态位置编码或可证明不随请求变化的权重派生量。视频连续片段可能复用时空特征，但只有输入区域、模型 revision、条件分支和时间采样都满足不变条件时才安全。LLM 的 prefix/KV reuse 已有多种实现；后续文献检索可重点考察跨模型、跨并行 rank 的一致性和调度成本，而不是重做基础缓存。

### 4. 通信路径必须与计算形状协同

GPU 类比中，AllReduce/NCCL 与 NVLink P2P 分别承担集合归约和点到点搬运。Ascend 上 HCCL、SDMA IPC、SIO IPC 也不能只按峰值带宽比较。启动成本、同步语义、buffer 生命周期、流依赖和 graph capture 都会影响临界路径。#12454 的数据是特定 payload 的 SDMA 微基准，不能替代模型里的 reduce-scatter。

图像 DiT 可探索计算与 VAE/TE 阶段重叠，但必须测共享 HBM/互联带宽争用。视频 DiT 需要考虑更大的激活和跨帧通信。LLM 可以把 prefill 与 decode 分开分析，因为两阶段的算力和内存访问模式不同。DistServe 提供了按 TTFT/TPOT SLO 分离 prefill/decode 的系统先例，迁移时要重新测 KV 传送、模型副本内存和互联条件。

### 5. OS、服务和后处理是系统的一部分

`mmap` 建立文件映射，不保证匿名内存和文件页缓存不会挤占 cgroup。`posix_fadvise` 是对内核页缓存的使用建议，不是强制即时回收。`memfd_create` 提供带文件描述符的匿名文件，可跨进程共享大缓冲。它们分别影响权重加载、IPC 和输出，必须按计时与内存边界归因。

图像 DiT 的 4K 输出会带来明显 RGB、PNG 和 Base64 临时体；视频会放大到帧队列和编码器缓存。LLM 常见的瓶颈是 tokenizer、网络和 batch 队列。服务端设计应报告端到端、尾延迟、CPU quota、主机内存峰值和 GPU/NPU 等待，不应把 HTTP fixture 的速度写成模型生成收益。

## 跨模型迁移矩阵

| 机制 | 高分辨率图像 DiT | 视频 DiT | LLM / 多模态模型 | 迁移前必须重新验证 |
|---|---|---|---|---|
| 常量折叠与拓扑重选 | 固定时间步调制、请求无关投影 | 时间位置、片段条件可能随帧变化 | 固定 adapter/位置参数，KV cache另计 | 数学不变条件、权重版本、精度、常驻空间 |
| 精确 tile 与稀疏 | 二维空间 tile、局部窗口 | 时空 tile、跨帧依赖、halo | 长 prompt、GQA/MQA 与 prefix | tile 对齐、尾块、负载均衡、质量 |
| 图缓存与动态 shape | 分辨率桶、VAE tile shape | 帧数、分辨率和 clip length 组合更多 | batch/token bucket 与 decode 循环 | 捕获成本、graph pool、shape 命中率和显存 |
| 并行与阶段调度 | DP/SP/PP 与 TE/VAE overlap | 帧块流水与跨层同步 | prefill/decode 分离与连续批处理 | SLO、尾延迟、缓冲峰值、通信量 |
| OS 与服务缓冲 | PNG/Base64、请求 IPC | 帧编码、队列背压、流式传输 | tokenizer、KV 传输、流式 token | CPU quota、cgroup、取消/超时和峰值 |

## 形成可复用系统设计的检查顺序

1. 定义工作负载和成功合同：输入 shape、请求到达、并发、输出质量、延迟或吞吐目标。
2. 建立设备与主机资源账本：每个阶段的计算、HBM、L2/片上、通信、CPU、文件 cache、workspace。
3. 画端到端关键路径并用设备 Event 分离异步等待和真实执行。
4. 对每个机制设置最小对照，纳入首次成本、fallback 和资源竞争。
5. 先在同设备同条件做 ABBA，再做不同 SKU 的稳健性；解释跨 SKU 反转时保留硬件事实与因果假设的差别。
6. 发布结果时同时列收益、代价、适用范围和未测边界。

## 参考研究与定位

- Dao 等人的 [FlashAttention](https://arxiv.org/abs/2205.14135) 以 I/O-aware tiling 减少 HBM 与片上 SRAM 之间的数据搬运，是精确 attention 的经典例子。
- Dao 的 [FlashAttention-2](https://arxiv.org/abs/2307.08691) 进一步优化并行分工、非矩阵运算和 warp 间通信，提醒实现不只取决于数学 FLOPs。
- Sheng 等人的 [FlexGen](https://arxiv.org/abs/2303.06865) 研究 GPU/CPU/Disk 层级上的权重、激活与 KV cache placement，适用于吞吐优先、延迟容忍的负载。
- Zhong 等人的 [DistServe](https://arxiv.org/abs/2401.09670) 按 prefill 与 decode 的服务目标解耦资源，展示按阶段差异建模调度的路线。

这些工作是研究背景，不表示本文比赛方案已实现或复现了论文系统。
