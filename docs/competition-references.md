# 比赛公开源码与工程参考

从机制、源码入口和实验代价阅读比赛方案。队伍及奖项按项目作者提供的最终名单整理，原公示日期及公开链接未随材料保留；条目标识不是排名。他队数据来自作者公开报告。源码优先链接记录版本，PR 保留讨论入口。

## 八支获奖队伍源码

| 奖项 / 队伍 | 主要机制 | 公开源码与版本 | 建议源码入口 |
|---|---|---|---|
| 冠军 · mesugaki_Grok | 固定步 AdaLN 折叠 → DP2/尾单 SP2 → TE/VAE overlap | [比赛版 `54272633`](https://atomgit.com/fantasydeaddream/MiniMax-H3-S6-BF16-V46C-PIGGY/tree/542726336a57e184db8c06921df31dde593dab93) | [dp2_proxy.py](https://atomgit.com/fantasydeaddream/MiniMax-H3-S6-BF16-V46C-PIGGY/blob/542726336a57e184db8c06921df31dde593dab93/dp2_proxy.py)；`patches/04_minimax_h3_bf16_hybrid_dp2_sp2_ppte.patch`；`benchmark.output` |
| 亚军 · grounds | Cube/Vector 混合流水、流式调制表、双分支调度 | [获奖版 `58c51a88`](https://atomgit.com/hypiasd/MiniMax-H3-Image/tree/58c51a88de05d21cb4d40503e39b4f92c33b6998) | [dual_stream_opt.py](https://atomgit.com/hypiasd/MiniMax-H3-Image/blob/58c51a88de05d21cb4d40503e39b4f92c33b6998/h3_opt/dual_stream_opt.py)；`h3_opt/csrc/h3_mix_kernels.asc`；`benchmarks/leaderboard.md` |
| 亚军 · 🐱 | 请求双副本、NZ 输出布局、行带流水、实际核数分派 | [M97 `91989a88`](https://atomgit.com/zhaoyifan28/ascend-h3-image-tuning/tree/91989a88f9690acc12808888cd099b841e2c0f0f) | `start.sh`；`csrc/h3_bf16_ops/`；README 的 M95/M97 配对记录 |
| 季军 · 一只不会飞的菜鸟& | HSDP 权重分片、双槽 SDMA IPC、全深度图、SHM ring | [源码 `6168be79`](https://gitcode.com/weixin_55973804/h3-image-a3-fast/tree/6168be799c45a1b4a974293bb50b5e9adb9cc9b1)；正式 Wave18 `557e9ae5` | `start-fast.sh`；`wave01-fast.patch`；Wave18/Wave22 原始实验 |
| 季军 · meijiaqi | 第五图分步迁移平衡两芯、稠密原生核、分组 VAE | [源码及报告 `5b44730b`](https://gitcode.com/meijq/minimax-h3-image-a3/blob/5b44730b1ea1089a5829d022cbe052380f6d76b2/PR_OPTIMIZATION_REPORT.md)；作者报告正式 `64bac913` | `PR_OPTIMIZATION_REPORT.md`；调度、latent 迁移及 VAE 分块实现 |
| 季军 · Token is All You Need | TP2、Strassen-Winograd、CATLASS 预载、Peer-HBM、响应分块 | [比赛版 `355606b7`](https://atomgit.com/m0_63005589/minimax-h3-image-npu-perf/tree/355606b7b70902a73836248253885af9d6494c82) | `plugin/m9_fc1.cpp`；`plugin/tp_overlap.py`；`plugin/fast_json.py` |
| 季军 · yuyuchen0204 | 默认 TP2 的 MTE/SIO tile 流水；可选非均匀 PP2 | [源码 `d500d492`](https://atomgit.com/weixin_73630761/MiniMax-H3-Image-Ascend-A3-PP2/tree/d500d4925428ac7e78da103acdfd53e72479cb26) | `kernels/tp2_mc2_epilogue.cce`；`docs/pipeline_design.md`，分别读 TP2/PP2 |
| 季军 · wzx040325 | 对端半权重槽免重组、token 长度配对、持久 Q tile 队列 | [版本 v26 `29ef9ede`](https://gitcode.com/wzx040325/minimax-h3-image-a3-opt/blob/29ef9ede92b5e1462878df8bad60b4cfe153c032/README.md) | [dit_opt.py](https://gitcode.com/wzx040325/minimax-h3-image-a3-opt/blob/29ef9ede92b5e1462878df8bad60b4cfe153c032/patches/dit_opt.py#L486)；`patches/h3_pairing.py`；`patches/h3_catlass_fa/src/fa_bf16_k2048.hpp` |

获奖标签、公开仓 head 与正式提交可能不同。例如 Wave18 与后续 Wave22、meijiaqi 公开 head 与正式 `64bac913` 分开记录。完整设备、时长和质量口径见[实战笔记](../notes/01-实战复盘-我们与获奖队伍全景对照.md)。

## 五项社区贡献奖

| 获奖团队 / PR | 可复用机制 | 公开来源与记录版本 | 建议源码入口 / 重点检查 |
|---|---|---|---|
| vanfff · vLLM-Omni #12698 | 按 offload 计划在加载时预放常驻组件 | [PR 与差异](https://github.com/vllm-project/vllm-omni/pull/12698/files)；测量改动 `c58a137f` | `diffusers_loader.py::_preplace_resident_components()`；共享 storage、量化、HSDP 跳过条件 |
| meijiaqi · ops-transformer #20236 | BF16 权重首次打包 NZ，避免重复布局转换 | [MR](https://atomgit.com/cann/ops-transformer/pull/20236)；实读头 `cef09749` | `experimental/ffn/matmul_swiglu/`；逻辑/物理形状、多核行覆盖、首次打包与 workspace |
| 一只不会飞的菜鸟& · vLLM-Omni #12455 | 预缺页共享内存环、消费者 lease | [PR 与差异](https://github.com/vllm-project/vllm-omni/pull/12455/files)；后续头 `b257e52` | `ipc.py`；容量、release 顺序、追踪清理和大尺寸回退；原 48 MiB 测量属于早期实现 |
| 🐶 · vLLM-Omni #12450 | 2 的幂次分块锁页、按 rank/组件管理预算 | [PR 与差异](https://github.com/vllm-project/vllm-omni/pull/12450/files) | `pinned_pieces.py::_capacities()`、`PinBudget.allocate()`；预算按实际容量计，pageable 回退与速度代价 |
| Tream · vLLM-Omni #12641 | 条带 PNG、并行校验及 metadata 回退 | [PR 与差异](https://github.com/vllm-project/vllm-omni/pull/12641/files) | `image_api_utils.py`；压缩级别分别测时间/内存，像素与文件字节契约分开 |

## 核心 Model-Agent 系统报告

| 团队 / 报告 | 阅读重点 | 和源码联合核对 |
|---|---|---|
| mesugaki_Grok · [#10456](https://gitcode.com/Ascend/model-agent/pull/10456) | 固定步折叠后容量与拓扑重选 | [固定版本报告](https://gitcode.com/Ascend/model-agent/blob/91dd752b151c0a5881491a0a130a3f4700af3be0/docs/model-reports/MiniMax-H3-Image-20261217-mesugaki_Grok-optimization-result.md)；官方 188.777 s 与本地波次分别读 |
| 一只不会飞的菜鸟& · [#10435](https://gitcode.com/Ascend/model-agent/pull/10435) | HSDP、权重 ring、全图与失败实验 | Wave18 正式 202.13 s、Wave22 本地对照、历史 TokenRefiner 实验分开 |
| meijiaqi · [#10562](https://gitcode.com/Ascend/model-agent/pull/10562) | 奇数批调度构造、分组 VAE 示例 | 合成组件不含真实状态迁移/质量；完整服务回到模型仓报告 |
| Token is All You Need · [#10434](https://gitcode.com/Ascend/model-agent/pull/10434) | TP2 原生核、Peer-HBM 与工程合规 | R57 正式时间与 R59 由公式反推的时间分开 |
| 大黄鸭 · [#10497](https://gitcode.com/Ascend/model-agent/pull/10497) | SIO IPC、错峰、pread/memfd、ARM 后处理 | 整体 197.18 s 与仅移相约 10.85 ms/图的 ABBA 增量分开 |
| Tream · [#10557](https://gitcode.com/Ascend/model-agent/pull/10557) | PP2、稠密原生核与主机编码 | Attempt14 正式 222.29 s；CPU 调度状态机与模型接入范围分开 |

进一步阅读：[公开 PR 研究](../evidence/peer-pr-study.md)、[九层导览](../notes/00-阅读导览与技术栈白话词典.md)。
