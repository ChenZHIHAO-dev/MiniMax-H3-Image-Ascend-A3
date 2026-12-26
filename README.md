# MiniMax-H3-Image on Ascend A3

面向 AI Infra 工程与社区复现的双芯推理优化项目：在 vLLM-Omni 上运行完整六步、4096×4096 文生图，围绕算子融合、张量/序列并行、通信、权重卸载与主机内存治理优化端到端服务。DiT 与文本编码器使用 BF16；VAE 保留 FP32 master 权重，在 BF16 autocast 内解码，不使用量化。

源码基于封存提交 `17fb518`；启动、配置、补丁、脚本与测试均按 Git blob 原样导出。参见[来源和文件指纹](docs/provenance.md)。

[架构](docs/architecture.md) · [复现](docs/reproduction.md) · [本地核验](docs/verification.md) · [质量边界](#质量与适用边界)

```mermaid
flowchart LR
    API[HTTP prompt + seed] --> TE[TE TP2 / 分层卸载]
    TE --> DiT[DiT TP2 / 6步 / 残差分片与通信融合]
    DiT --> VAE[VAE 分块合批 / FP32 master]
    VAE --> PNG[4K PNG + HTTP]
```

## 同条件端到端结果

同一 Ascend910_9382 双芯、C5 并发、固定提示词/种子、4K、完整六步；每组一次预热后 15 张，以下为总墙钟除以张数的吞吐均摊时间，包含客户端响应处理，不含启动。基线 `a778d66` 与最终提交 `17fb518` 在各档使用相同资源协议。B/C 是在 9382 上限制计算流，并非实测物理 9362。

表中 AIC/AIV 均为每个 Die 的核数或流上限；服务 CPU 数是两 rank 所用亲和集合的大小。

| 档位 | 两组相同资源 | 基线 s/image | 最终 s/image | 时间下降 |
|---|---|---:|---:|---:|
| A | 物理 24 AIC / 48 AIV，每服务 8 CPU，无额外 holder | 14.479 | 13.368 | 7.68% |
| B | 流限制 20 AIC / 40 AIV，8 CPU，64 GiB holder | 16.694 | 15.710 | 5.90% |
| C | 流限制 20 AIC / 40 AIV，2 CPU，80 GiB holder | 17.034 | 16.169 | 5.08% |

cgroup 内存硬上限为 128 GiB；六个正式组共 90/90 请求成功，未记录 OOM kill。holder 是额外常驻内存占位，不代表服务本身占用 64/80 GiB。内存接近上限且出现 failcnt，因此保留压力条件解释。完整精度值和资源记录见[对称档位结果](evidence/symmetric-profiles/symmetric-profile-results.json)。这三档分别比较各自配对条件，不拼接历史异档数字。

**官方结果单列：**基线 `a778d66` 的历史官方得分为 **53.060811**，15 张用时 **281.635 s**。该结果属于基线；现有官方日志未提供可绑定最终 `17fb518` 的正式得分。上表为本地同条件补测。

## 质量与适用边界

同一 B 档另做串行英文 10 题、同种子 20269101–20269110 的质量对照，全部返回 4K PNG。OpenAI CLIP ViT-B/32 图文余弦均值 `0.354856 → 0.358173`，相对增加 **0.9347%**；最差单题相对下降 **2.9714%**。平均图像 PSNR 为 **21.279 dB**。

**内部质量门禁未通过：**均值相对阈值 −0.3% 通过；最差单题阈值 −1% 与平均 PSNR 28 dB 未通过。这里的 CLIP 均值提高不能替代逐题与像素差异检查。B 档串行中位请求时间 `18.190 → 18.365 s`，最终版慢 0.175 s；该质量轮未设置速度收益要求。质量轮与 C5 吞吐轮独立。

见[质量摘要](evidence/quality-en10/quality-en10-summary.md)与[逐题结果](evidence/quality-en10/quality-en10-results.csv)。最终组合包含改变归约顺序的残差序列分片与通信融合，不能称整个最终版逐像素等价；局部 Q/K 融合、布局优化及共享存储的等价证据只适用于各自验证范围。

## 实现要点

- **算子与布局：**融合注意力前后处理、Q/K RMSNorm 与 RoPE；Bc40 稠密注意力、FP32 对角矩阵双缓冲；跨层门控与归一化融合减少中间读写。
- **通信与并行：**TE/DiT TP2；残差序列分片，按设备条件选择 AllGather+MatMul 与 MatMul+ReduceScatter，减少独立通信与全量中间张量。
- **内存与加载：**文本编码器分层卸载，常驻层直接放置，绑定共享存储减少重复分配；NFS/NFS4 上按分片同序加载与页缓存提示，XFS 自动关闭该协议。
- **运行可靠性：**正式 `start.sh` 准备隔离的固定版本引擎与可校验补丁，双 rank 守卫核验设备与契约，保留关闭开关和条件外回退。

架构、阶段和默认选择见[架构说明](docs/architecture.md)。局部微基准收益不直接等同上表整体收益；最终组合仍需满足目标提示词分布的质量要求。

## 公开贡献

| 项目 | PR / 当前验证版本 | 状态 | 工作与证据 |
|---|---|---|---|
| vLLM-Omni | [#12345](https://github.com/vllm-project/vllm-omni/pull/12345), `7d27aa3` | Open，等待评审 | Q/K 联合 RMSNorm+RoPE；Ascend 形状与工作负载验证，保留长度相关收益边界，默认关闭 |
| vLLM-Omni | [#12346](https://github.com/vllm-project/vllm-omni/pull/12346), `7411657a` | Open，等待评审 | 分层卸载共享存储；RTX 6000 Ada 独立回归 80 次 forward 输出完全一致，内存生命周期检查独立于本项目整体吞吐 |
| MindIE-SD | [#1148](https://gitcode.com/Ascend/MindIE-SD/pull/1148), `f805ac2` | 以 PR 页面为准 | Laser attention 原生优化；指定版本设备 A/B 与数值检查 |
| MindIE-SD | [#1150](https://gitcode.com/Ascend/MindIE-SD/pull/1150), `08e3a505` | 以 PR 页面为准 | 注意力掩码边界修复；CPU UBSan 与设备验证范围分别记录 |
| Model-Agent | [#10584](https://gitcode.com/Ascend/model-agent/pull/10584), `14f24d8a` | 以 PR 页面为准 | 提交系统报告、资源口径与复现材料 |

PR 为贡献记录，表中版本用于绑定证据，不表示已合并。#12345/#12346 当前只读核验为 open；其他状态以链接为准。[公开贡献研究](evidence/peer-pr-study.md)含更广泛案例，历史记录日期与当前 head 可能不同。

共享存储的 CUDA 独立验证见 [RTX 6000 Ada 回归评论](https://github.com/vllm-project/vllm-omni/pull/12346#issuecomment-8054171545)。这是该补丁的跨设备功能证据，不是 A3 最终模型质量门禁的替代。

## 复现入口

以下命令在 Ascend A3 双芯镜像中、仓库根执行。参考镜像为 `quay.io/ascend/vllm-omni:minimax-h3-image-a3`；权重由平台或有权限的用户准备，不随仓发布。本次发布准备在 CPU 主机执行静态与引擎准备单测，未重跑 NPU 推理。

```bash
bash start.sh --help
```

```bash
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

默认监听端口 18089，`GET /v1/models` 检查模型别名，`POST /v1/images/generations` 为生成入口。CLI 可用 `--port` 修改端口，`--model-dir` 覆盖权重路径。正式引擎固定为 vLLM-Omni `eb8b991ff692c3c304472044ef18772c65bc7eee`；从镜像本地源码准备隔离目录，补丁与指纹随源码发布。

服务就绪后，单题冒烟使用真实入口；`--base-url` 显式覆盖脚本历史默认端口：

```bash
python3 scripts/smoke.py --base-url http://localhost:18089 --request examples/zh4k-001.json --out local/runs/smoke-001
```

C5 计时使用从对称档位原件提取的真实客户端：

```bash
python3 tools/bench_concurrent.py --base-url http://localhost:18089 --out local/runs/c5-001 --concurrency 5 --warmup 1 --requests 15 --label A-final
```

输出 `bench_report.json` 中 `formal_seconds` 与 `seconds_per_image` 为客户端墙钟；`projected_score` 只是公式估算。每次使用新的结果目录，检查所有请求成功和图像规格。B/C 的实际流限制补丁、CPU/holder/cgroup 协议须先按[复现细节](docs/reproduction.md)安排，再运行客户端。

复现实验应分别保存提交/补丁指纹、物理芯片身份、流 AIC/AIV 上限、服务/客户端亲和性、cgroup 硬限额、holder 实际 RSS、预热及请求顺序、固定种子、HTTP 输出哈希、总墙钟、HBM 与 OOM 计数。只改其中一项后重新配对测量。不能把降低流限额直接称作物理 SKU 切换。

## 阅读材料

1. [导览与 L0–L8 白话词典](notes/00-阅读导览与技术栈白话词典.md)
2. [实战复盘与获奖队伍对照](notes/01-实战复盘-我们与获奖队伍全景对照.md)
3. [Transformer、视频 DiT 与多模态推理共性](notes/02-从MiniMax-H3到一类Transformer与视频DiT.md)
4. [科研问题与双树方法论](notes/03-科研选题与论文Idea提炼（双树方法论）.md)

本仓保留源码、补丁、测试与小体积可追踪证据。逐轮实验目录、原始图像、大归档、私有运行历史与访问配置保留在非发布归档。源仓元数据声明 Apache-2.0；[许可证说明](docs/licenses.md)区分声明、现有第三方许可和模型权重。
