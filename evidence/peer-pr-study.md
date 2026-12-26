# MiniMax-H3-Image 昇腾 A3 优秀作品与上游 PR 技术复盘

## 一、榜单与可核实的技术证据

本次根据用户提供的榜单、PR 登记表，读取 27 条 vLLM-Omni PR 正文、10 条 GitCode PR 正文，并核对 10 条重点 GitHub PR 的实际补丁和相关评审讨论。高分作品的私有提交仓无需访问，以公开技术报告、PR 补丁和作者公开的实测为资料。本文未复跑其他队伍的实验。

| 作品 | 榜单分 | 公布的 15 图正式总耗时 | 均摊 | 技术资料 |
|---|---:|---:|---:|---|
| meijiaqi | 84.256927 | 缺失 | 缺失 | 截图未给出对应 PR 或公开报告 |
| 凤小幽 | 79.508601 | 缺失 | 缺失 | [vLLM-Omni #12639](https://github.com/vllm-project/vllm-omni/pull/12639)，VAE tile graph |
| mesugaki_Grok | 68.537168 | 188.777 s | 12.585 s | [Model Agent #10456](https://gitcode.com/Ascend/model-agent/pull/10456)，完整报告 |
| 大黄鸭 | 67.136412 | 197.18 s | 13.145 s | [Model Agent #10497](https://gitcode.com/Ascend/model-agent/pull/10497)，完整报告 |
| AnoyoS | 67.015368 | 缺失 | 缺失 | [#12257](https://github.com/vllm-project/vllm-omni/pull/12257)、[#12287](https://github.com/vllm-project/vllm-omni/pull/12287)、[#12263](https://github.com/vllm-project/vllm-omni/pull/12263) |
| l168386317 | 66.661584 | 200.03 s（报告中的评测） | 13.335 s | [Model Agent #10559](https://gitcode.com/Ascend/model-agent/pull/10559) |
| 一只不会飞的菜鸟& | 66.515614 | 202.13 s（报告中另一提交 Wave18，66.3116 分） | 13.475 s | [Model Agent #10435](https://gitcode.com/Ascend/model-agent/pull/10435)、[#12454](https://github.com/vllm-project/vllm-omni/pull/12454) |
| 本项目 czhtree | 53.060811 | 281.635 s | 18.776 s | 官方 a778d66 归档 |

68.54 分报告比本项目最高分的正式总耗时少 92.858 s（32.97%），即每图少约 6.19 s，吞吐约 1.49 倍。两个成绩对应不同评测时点与整体方案，不能把差异完全归因于某一个算子。79.51 分队伍的 VAE PR 有明确组件证据，其完整推理架构仍待公开材料。

## 二、最值得学习的架构成果

### 1. AdaLN 权重体积与双芯并行拓扑

[mesugaki_Grok 原始报告](https://gitcode.com/Ascend/model-agent/blob/91dd752b151c0a5881491a0a130a3f4700af3be0/docs/model-reports/MiniMax-H3-Image-20261217-mesugaki_Grok-optimization-result.md) 报告：TP2 时每 die 的 AdaLN 权重约 26 GiB；针对固定 PDD 时间步，以原精度在线计算与请求无关的调制常量，释放约 25.9 GiB HBM，从而支持更灵活的执行拓扑。请求相关条件仍应完整计算，推广时须验证任意允许时间表及条件参数，固定时间步优化适用范围需明确。

其主负载在两芯分别运行独立请求（DP2），单一剩余请求切换 Ulysses SP2，文本编码器以 25+25 层流水分布，并将下一请求 TE 与当前 VAE 交叠。报告列出的 C=2 为 25.959 s/2 图，尾单 SP2 约 13.255 s，官方 C=5 15 图 188.777 s；官方 CLIPScore 0.397442。公开对照中 DP2/SP2 生成像素存在差异，质量由同条件实验检验。

本项目 exp-004 的 TP1/DP2 加载失败，exp-087 已探索 PP2（15 图约快 3.4%，单请求慢约 11 s，当轮质量门未过）；最终采用 TP2 与残差 SP/MC2。先解决 HBM 容量，再比较各阶段不同并行方式，是比反复调 TP 内核更大的架构机会。

### 2. 芯间数据搬运、能源与真实设备

[大黄鸭原始报告](https://gitcode.com/Ascend/model-agent/blob/a2e3cc2d0ff3c74661fb1047a9374116f7278d81/docs/model-reports/MiniMax-H3-Image-20261218-getupandwashits.md) 公开了 CATLASS zN、融合 GEMM/门控/残差/Norm、SIO IPC、分阶段反相推进以及步级调度。其官方记录从 220.70 s（submit-30，63.22 分）持续降低到 197.18 s（submit-41，67.14 分），CLIPScore 0.395105。报告中单 die 和双 die 样例分别约 12.03 与 13.03 s，双芯功耗接近 750 W；其同温 ABBA 的仅移相实验净省约 10.85 ms/图，说明错峰收益应单独测量，实际目标是减少能量与暴露等待。

[#12454](https://github.com/vllm-project/vllm-omni/pull/12454) 实现 ACL runtime IPC 共享设备内存、异步 SDMA D2D pull、双缓冲权重 ring，并在 IPC 建链失败时统一回退 collective。9362 双芯、367.5 MiB×8 层的 graph 微基准从 2.883 降至 2.191 ms/层，带宽 133.7→175.9 GB/s/方向（1.32×），capture 35.6→3.1 ms，整个 payload 校验精确；eager SDMA 数据与 graph 数据须分别分析。公开补丁是可复用 primitive + 基准，不代表用户现有 TP2 全部通信可直接切换为 SDMA。

本项目实测 exp-206、218 MC2 融合在限核 9382 有净收益，官方 9ba4151 整体变慢。高分报告的共享功耗观察说明物理限核模拟仍须验证频率、功耗、真实集合通信路径和并发重叠。后续同机全核/限核、单 die/双 die、auto/强制路由均应保留分开记录。

### 3. VAE 与服务链路

- [#12639](https://github.com/vllm-project/vllm-omni/pull/12639) 将 VAE tile stream graph 的启用与 DiT 的 enforce-eager 解耦，同时保留用户显式关闭图的配置和参数检查。作者报告 4K 6 步组件对比：11.99→1.99 s（单 die 8 streams），双 die patch-parallel+8 streams 为 1.03 s，PNG 一致。评审曾指出 eager batching 不应重新打开图捕获，作者在 f24243d 修订。
- [#12464](https://github.com/vllm-project/vllm-omni/pull/12464)：441 tile 的 FP32 网格通过保持角点原始邻居语义、原地融合及直接写输出减少整体复制。组装 9.896→8.723 ms，峰值分配 1285.51→691.50 MiB；双 rank 完整 VAE 解码约 894→891 ms，峰值减少 924.76 MiB。完整输出、原图、测量 CSV 和复现脚本均可访问。
- 68.54 分报告中 VAE 合批+2D RoPE 缓存+Ascend C 组件 6.26→0.42 s。大黄鸭报告公开了小序列 VAE attention（S=261,D=64）及 L0C FP32 bias 注入模板，保持中间计算顺序并补搬运同步。
- [#12455](https://github.com/vllm-project/vllm-omni/pull/12455)：预缺页 POSIX 共享内存 ring + 可复用 pinned D2H，ARM64 48 MiB RGB IPC 36.42→2.88 ms/frame，minor faults 1305→102。大黄鸭采用 memfd 避开只有 64 MiB 的 <LOCAL_PATH> ARM 硬件 CRC32/NEON 的 C++17 PNG+Base64。
- [#12257](https://github.com/vllm-project/vllm-omni/pull/12257) 缩短大中间 buffer 生命周期，直接 Base64 转字符串。4K 91.663→79.273 ms、tracemalloc 192.050→112.024 MiB，逐字节一致。
- [#12431](https://github.com/vllm-project/vllm-omni/pull/12431) 单遍 row-aligned 多线程 PNG，4K RGB 51.30→30.57 ms，traced 内存 192.1→96.1 MiB，像素准确。
- [#12427](https://github.com/vllm-project/vllm-omni/pull/12427) 将对新建乘法结果的 clamp 改为原地，4K RGB 减少 192 MiB FP32 临时分配。

本项目 exp-056 已将随机 latent 单 rank 441 tile 从 9.20 降到 1.028 s（batch32）；exp-115 设备事件中真实 VAE 为 0.544 s、TE 0.362 s、DiT 13.843 s，exp-095 无压缩 PNG+Base64+JSON 约 0.08–0.11 s。进一步优化 VAE/PNG 仍有工程价值，但应以已优化版本为基线，主要时间预算仍在 DiT 及其并行关键路径。

### 4. 从硬件形状和存储生命周期优化

| PR | 机制与证据 | 对本项目的意义 |
|---|---|---|
| [#11783](https://github.com/vllm-project/vllm-omni/pull/11783) | 单 tensor 48/48/32 分块各读一次，head block=28/56 等，对齐时不做 padding mask，bt=4。9382、S16640：H28 2.147→1.582 ms（Q+K）；H56 4.312→2.481 ms。H4/12 回退，最大误差 0.03125 | #12345 最直接相邻工作，需同机比较，学习精确 tile 和单次加载 |
| [#12370](https://github.com/vllm-project/vllm-omni/pull/12370) | Eagle 中同一 RoPE tensor 的 cos/sin 解包按 version/shape 复用；300 次 11.064→0.234 ms；绕过 inference tensor，限定 version-tracked 路径 | 对比 native/Eagle/joint 的真实 provider，明确缓存生效范围 |
| [#12429](https://github.com/vllm-project/vllm-omni/pull/12429) | 连续 16 对齐 hidden width 精确 block_n，减少 next-power-of-two 空 lane 和 mask；H3072 indexed scale/shift 0.497→0.290 ms | 5376→8192 的掩码开销、UB 压力及分块选择值得剖析；部分归约有 BF16 微差 |
| [#12326](https://github.com/vllm-project/vllm-omni/pull/12326) | 先投影 2048 对门控通道，Vector 激活与后 5120 对 Cube 投影并行，长序列 FC1+SwiGLU 降幅 4.52–8.72%，独立原型 | 与现有 GEMM/通信重叠形成互补，学习 Cube/Vector 双流水 |
| [#12430](https://github.com/vllm-project/vllm-omni/pull/12430) | SP reverse all-to-all 删除多余预复制；16384/H16 0.678→0.571 ms，少 64 MiB，torch.equal | 所有 reshape/transpose/contiguous 前后核对存储所有权 |
| [#12369](https://github.com/vllm-project/vllm-omni/pull/12369) | 有效 Q/K 等长、无 query_ranges、长度>=4000、后缀填充>=512 时裁掉死 Query 行后零填回，实测选取条件后 1.02–1.22× | 根据净收益拐点设计路由，验证输出死区和不等长语义 |
| [MindIE-SD #1015](https://gitcode.com/Ascend/MindIE-SD/pull/1015) | 将 LaserAttention 长序列 q != kv 的硬编码过滤改为一般能力检查；15 组精度通过，多个 shape 运行时选优，已合并 | #1148 必须验证新支持的非等长、D64/D128、FP16/BF16 路径 |
| [MindIE-SD #1027](https://gitcode.com/Ascend/MindIE-SD/pull/1027) | FIR 重采样把六组系数加载移出 persistent 循环，并扩展 int64 索引；1.97–2.24×、38 CPU UT | 片上循环不变量、整数索引和回归覆盖的典型贡献 |
| [#12371](https://github.com/vllm-project/vllm-omni/pull/12371) | 可选串行 lazy 分片读取后 fadvise 回收，两轮 32 GiB cgroup 峰值文件缓存 30.13→15.49 GiB；串行单独171.978/503.495 s，回收后345.199/532.231 s | 内存与 I/O 时间独立报告；我们的同序加载可设计冷/热缓存对照 |
| [#12287](https://github.com/vllm-project/vllm-omni/pull/12287) | unpinned 多 rank DLO 共享 checkpoint mmap，用双槽 staging 取代每层私有权重 shard；模拟 50 块相关 buffer 64.163→2.567 MiB | #12346 之外的不同 offload 策略；CPU 数据与真实服务内存峰分开 |
| [#12263](https://github.com/vllm-project/vllm-omni/pull/12263) | 非 CUDA 用 CPU safe_open，AdaLN 预算按行算，超预算仅单步 transient，请求退出释放；1 MiB 预算例峰值 55.494→9.249 MiB | 精确常量投影的生命周期、NFS 重读与启动占用 |
| [#12456](https://github.com/vllm-project/vllm-omni/pull/12456) | 5 个已排队纯文本请求独立 ID 批编码，TE 413.06→124.61 ms，1024×1024 5 并发总时长降 1.39% | 请求级真实合批、取消及隔离，整链收益要实测 |
| [#12640](https://github.com/vllm-project/vllm-omni/pull/12640)、[#12219](https://github.com/vllm-project/vllm-omni/pull/12219) | TP 投影共识投票按步合并并处理失效；两者竞争相近 | 本项目已有去逐层主机同步，后续学习缓存一致性接口，避免重复贡献 |
| [#12642](https://github.com/vllm-project/vllm-omni/pull/12642) | PP2 状态机6N+1 tick，限制 Stage1 活跃中间值，12 CPU UT；尚未接入实际推理 | 设计调度不变量及入队/取消/顺序测试 |

另外 [#1038](https://gitcode.com/Ascend/MindIE-SD/pull/1038) 修复 multi-batch 维数和布局错误并已合入；[CANN #19259](https://gitcode.com/cann/ops-transformer/pull/19259)、[#19468](https://gitcode.com/cann/ops-nn/pull/19468) 对 UB 预算、整数截断、跨流水依赖、空输入做边界验证；[#1048](https://gitcode.com/Ascend/MindIE-SD/pull/1048) 排查 sparse estimate 内存越界、尾块和共享 tiling 竞态。后两类涉及量化或稀疏模块的维护独立于本项目稠密零量化推理策略。

## 三、现有四项 PR 的完善与 A3 实验安排

1. **vLLM-Omni #12346（优先）**：同一当前 head 921f398，仅切换 low_cpu_mem_usage，确认 shared encoder loader 与 adoption 命中。fresh process ABBA，记录启动时间、并发 RSS/匿名内存、PSS、cgroup peak、每芯 HBM、相同输入生成结果；一次/持续 pinning 失败、显式 pageable 路由及真实 H2D。参照 #12371 把文件缓存和匿名内存独立报告，参照 #12464 附原始 CSV、版本与复现脚本。已完成本地 20 CPU UT 和方法级 fault injection，A3 端到端待补。
2. **vLLM-Omni #12345**：现有联合核在短中序列稳定获益，长序列混合且单独长序列轮回退。实际源码 qk_norm_rope.py 中 _apply 路径先读整行做 RMS，随后再读旋转片及尾部；#11783 为单 tensor、精确 48/48/32、无补齐 head block 的不同实现。之前 headmajor、group4、reuse、scalar2、tokenheads 均已停用。优先对同一输入做 native / 当前 joint / 公开 #11783 当前 head 三臂对照，单独评估单次加载、连续 head 分片以及 UB/访存、核间负载。保留运行期长度编译 1 次的证据，测试 H=4/12/28/56、Q/K heads 不同、D128 rotary96、128–16528、20/24 AIC、8 CPU，两种交错运行顺序，保留真实精度边界和所有原始结果。若新方案修改归约顺序，独立验证绝对/相对误差、BF16 rounding 和 V alias。以实测找到适用区间，必要时将融合限定为短中序列；与 #11783 有功能重叠，明确独立贡献和来源，避免重复引入代码。
3. **MindIE-SD #1148**：依据现有 #1389 pre-commit 两文件失败日志先落实格式修复路径，维护者确认后推进全量编译、UT。沿 #1015 已合主干的 shape 扩展验证：Q!=KV、FP16/BF16、D128/D256 等实际支持组合、尾部 masked tiles、足够连续重复和配对原版，记录 bitwise/数值门、两种计时顺序及设备健康。已有 A3 16640 ABBA/BAAB 15.853795→15.607820 ms（-1.55%）可保留。
4. **MindIE-SD #1150**：当前 CPU 0–128 的 129 长度 UBSan 证据扎实。补充真机长度 63/64/65 及掩码两字对应关系，覆盖可触发 reverse-mask helper 的真实 shape。新版 dev 同步时保持两项 PR 独立，使用原有 CPU 回归及增量静态检查。

设备启动后先核软件版本和芯片健康，测定每轮实际资源；单任务独占。后续按项目现有实验索引补上 24 AIC/全 CPU、24 AIC/8 CPU、20 AIC/8 CPU、20 AIC/2 CPU 的关键同条件矩阵。当前模型提交封板，补测面向既有公开贡献和本地学习。确认结果及补丁后由作者审核发布。

## 四、按 AI Infra 系统层级划分的技术图谱

以下以优化直接修改的层级为主要归属，并用模型并行、内存、服务等交叉影响解释系统收益。阶段（TE、DiT、VAE、PNG）与层级是二维关系，例如 VAE 的优化既可以发生在 Ascend C kernel，也可以发生在框架调度层。

| 层级（从底层向上） | 主要问题和技术 | 优秀作品中的具体例子 | 本项目已有证据及待研究内容 |
|---|---|---|---|
| L0 硬件资源与能效 | AIC/AIV 配比、频率、共享功耗限制、L2/HBM 容量、拓扑；减少能耗、控制高功耗核的并行时序 | 68.54 分的双 die 反相调度；67.14 分的同温 ABBA 功耗观察，单纯错峰收益较小 | 24/20 AIC、CPU 亲和与压力模拟；需采真实功耗、频率、两 die 并行轨迹 |
| L1 原生算子与微架构 | Cube M/N/K 切分、Vector lane、尾波、UB/L1/L0 双缓冲、事件依赖、在线 Softmax | 67.14 分 CATLASS zN、L0C bias、LaserAttention UBACC；#12326 FC1+SwiGLU Cube/Vector 流水；#1027 FIR 循环外提 | NZ/自适应 GEMM、LaserAttention pipeline 与 compact diagonal；#1148 同步优化、#1150 掩码边界属于此层 |
| L2 数据布局与局部访存 | Tensor stride、ND/NZ、packed QKV、减少 transpose/contiguous/cat、原地临时张量、buffer 复用 | #11783 单 tensor 精确 48/48/32 片段，head tile 去 mask；#12429 exact-width indexed modulation；#12370 解包布局复用；#12464 VAE 网格拼接 | QK/RoPE 融合和布局核、紧凑对角矩阵、跨层 gate-residual-norm；#12345 同层的直接相邻工作为 #11783 |
| L3 编译与执行运行时 | JIT specialization、runtime shape/stride、tiling/autotune、图捕获与 replay、stream/launch；编译缓存和执行图分别测量 | #12639 VAE stream graph 与 eager 解耦；67.14 分共享图池及 shape 回切；#11783 编译拒绝后的回退 | exp-079 消除长度特化；#12345 9种长度仅1次编译，已有空缓存证据；NPUGraph 整体图的初始优化范围较有限 |
| L4 模型计算图与模块 | 在保持等价有效计算的条件下融合算子链、预计算独立常量、去死 padding、分块重排、精度边界 | 68.54 分 PDD/AdaLN 释放 25.9 GiB/Die；#12369 有效前缀查询切片；#12263 精确在线投影预算；VAE 441 tiles 合批 | 调制投影重算与合并 AllGather、VAE 合批；优先研究完整模型的独立常量提取及参数适用域 |
| L5 分布式通信与传输 | HCCL AR/AG/RS、all-to-all、互联 DMA/SDMA、通信缓冲与同步、计算通信重叠 | #12454 跨 die SDMA IPC 与双槽 ring；#12430 reverse A2A 去预拷贝；67.14 分 SIO IPC；#12640/#12219 合并 TP host sync | 两段 GEMM 异步 AllReduce、AGMM/RS、调制合并通信；需真实9362路径与临界路径剖析 |
| L6 模型并行与请求调度 | TP/DP/PP/SP/HSDP，模块间放置，基于并发的策略切换，pipeline bubble，批处理与尾单 | 68.54 分 DP2→SP2、TE PP2、VAE piggyback；#12642 PP2 1F1B 状态机（未接入推理）；#12456 纯文本队列批编码 | TP2、残差 SP、早期 PP2 和 DP2 探索、TE/VAE overlap 未稳定；释放 HBM 后重新评价 DP/SP/PP |
| L7 内存管理和 checkpoint I/O | 直接设备构建、锁页内存、mmap、共享页缓存、NFS 分片读取、分层卸载与权重预取；区分 anonymous/file cache | #12287 mmap 双槽 staging；#12371 fadvise；#12263 AdaLN budget；67.14 分 tensor 内 pread、多线程 I/O | #12346 预绑定和直接设备构建、26 分片锁步读取、TE residency；重点缺当前 head 的完整服务独立消融 |
| L8 服务端和后处理 | 请求接收/排队、IPC、H2D/D2H、Python 对象和大 buffer 生命周期、PNG/Base64/网络传输 | #12455 shared ring + pinned D2H；#12257/#12431/#12641 并行或少复制 PNG；#12427 原地 clamp；67.14 分 memfd 与 ARM CRC/NEON | 4K 无损 PNG 快速路径和原有服务计时（exp-095 0.08–0.11 s）；当前优化重点取决于真实阶段占比 |
| 跨层：性能分析与可靠性 | 设备 events、msprof、PMU、实际命中计数、同温/同负载 ABBA、数值/并发/边界检查、CI | #10559 按采集文件隔离通信和融合候选分析；#10456/10497 系统报告；#19259/#19468 等算子边界回归 | 正式墙钟、CPU 限制、精度、HBM、PSS 记录；补实际 9362 profiling、独立重复和完整证据链 |

### 队伍侧重点（依据已公开的内容）

| 队伍/榜单分 | 最突出的层级 | 其他层级 |
|---|---|---|
| 凤小幽 79.51 | L3 VAE tile graph | L6 双 die patch parallel；完整高分方案未公开 |
| mesugaki_Grok 68.54 | L4 AdaLN 常量、L6 弹性 DP/SP/PP | L0 功控、L1/L2 原生核与布局、L7 NFS、L8 PNG |
| 大黄鸭 67.14 | L1 CATLASS 原生内核、L5 SIO 通信、L0 共享功耗 | L3 graph、L4 AdaLN、L6 步级调度、L7 pread、L8 memfd/PNG |
| AnoyoS 67.02 | L7 共享 mmap 和缓存预算 | L8 PNG 内存与字符串复制 |
| 一只不会飞的菜鸟& 66.52 | L5 SDMA IPC、L6 并发 TE 批处理 | L0 功耗、L7 HSDP、L8 SHM ring、L2 VAE 组装 |
| l168386317 66.66 | 跨层性能分析工具 | L1/L5 瓶颈和通信重叠分析 |
| pop_aiminer 63.18 | L1/L2 Triton 精确分块、L5 A2A 数据移动 | L8 PNG、算子安全回归 |
| Tream 62.95 | L6 PP2 调度状态机、L5 TP 共识合并 | L8 并行 PNG；PP2 PR 主张限定在 CPU 调度不变量 |
| 本项目 53.06 | L1/L2 核与布局、L5 TP/MC2、L7 低内存加载 | L3 runtime stride、L4 VAE/调制模块、L8 输出；L6 已探索，尚未形成更有效的拓扑组合 |

### 层级间的约束与面试分析方法

从端到端关键路径出发，逐层问：计算有没有冗余、数据在哪一层存储、每一层搬多少字节、哪处存在同步或空闲、编译与 host 发射是否造成等待、通信是否暴露、并行拓扑是否适配资源/并发，以及输出是否按合同完整返回。层内指标和跨层收益使用不同的实测对照。

本项目后续重点是 L1/L2 的精确 tile 和访存、L3 的可复用图与编译、L5 的真实芯间通信，以及 L6/L7 联合的内存与并行拓扑。当前四项公开 PR 的技术含金量集中在 L1/L2/L3/L7，后续补强证据即可；新架构探索保留在本地学习与独立实验分支。


## 五、登记表复查与新增案例（报告第 10 章）

飞书只读登记表（最近修改显示 12 月 20 日）逐行核查：53 条有效贡献链接（不含示例和空链接），vLLM-Omni 32、Model Agent 13、MindIE-SD 6、CANN ops-transformer 1、ops-nn 1。本轮补读 16 条正文，与上轮 37 条合计 53；重点技术的补丁、评审和作者公开原始指标用于章节取舍，复盘未独立执行同行代码。

| 新增资料 | 主要指标及实验口径 |
|---|---|
| [MindIE-SD #1206](https://gitcode.com/Ascend/MindIE-SD/pull/1206)、[#1207](https://gitcode.com/Ascend/MindIE-SD/pull/1207) | Wave-11b 官方 9362，189.650 s/15；Wave-12 9382 限20/40、8 CPU，167.490 s/15。两篇共用整体记录。FA3 中间 FP16 与 BF16/FP32 边界如正文所述。同温 swizzle 对照 167.308→167.389 s，148.094→147.897 kJ，932.5→924.8 W。 |
| [#12646](https://github.com/vllm-project/vllm-omni/pull/12646) | Gloo CPU 投票替代设备路径，20.024→19.250 s，作者报告精确相同；比较实际同步及 CPU 配额。 |
| [#12647](https://github.com/vllm-project/vllm-omni/pull/12647) | VAE batch 尾块填充，图捕获从两种形状到一种，workspace 降约45%；补齐计算有代价。 |
| [#12648](https://github.com/vllm-project/vllm-omni/pull/12648) | 4K C5 15 图，wave 265.327、qkv 265.806、pitch 262.658、joint 261.456、joint+p2p 254.421 s；300 次交换 reserved 8178.9→188.7 MiB，34/34 像素一致。 |
| [#12649](https://github.com/vllm-project/vllm-omni/pull/12649) | H5376 微链 0.924→0.519 ms；15 图 254.421→250.963 s，HBM 54.5→53.0 GiB。 |
| [#12650](https://github.com/vllm-project/vllm-omni/pull/12650) | VAE 664.3→411.7 ms；248.337→247.258 s/15。A/B PSNR 54–55 dB。 |
| [Model Agent #10453](https://gitcode.com/Ascend/model-agent/pull/10453) | Actor 官方 204.876846 s，65.853859 分，CLIPScore 0.390597。 |
| [#10491](https://gitcode.com/Ascend/model-agent/pull/10491) | 报告版本 60.30 分，与榜单 65.71 分不同。 |
| [#10426](https://gitcode.com/Ascend/model-agent/pull/10426) | 两个公开请求 HTTP 44.191→40.991 s，同环境 7.24%。 |
| [#10558](https://gitcode.com/Ascend/model-agent/pull/10558) | 9362 TP2 两条公开 prompt，中位数 36.218→22.234 s。 |
| [#10501](https://gitcode.com/Ascend/model-agent/pull/10501) | 9362 CANN9.0 Triton3.2.1；环境能力与本项目不同。 |
| [#9771](https://gitcode.com/Ascend/model-agent/merge_requests/9771)、[#9772](https://gitcode.com/Ascend/model-agent/merge_requests/9772) | 历史 INT8 只作为独立探索；v18 BF16 官方 349.816573 s、41.697238 分，本地 265.922 s，驱动存在差异。 |
| [#10557](https://gitcode.com/Ascend/model-agent/pull/10557)、[#10560](https://gitcode.com/Ascend/model-agent/pull/10560) | 公开报告分别核对本地与正式结果，实验条件不一致时保留独立记录。 |


