# 源码从哪里读

项目的推理接入和自写 Triton 内核可以在本仓直接阅读。Ascend C 的改动随封板版以源码差异和编译对象交付。内核完整文件需要从指定的 MindIE-SD 基线取出，再应用与该版本匹配的补丁。

| 代码层 | 阅读入口 | 内容 |
|---|---|---|
| 服务与模型接入 | [`start.sh`](../start.sh) · [`release_worker.py`](../scripts/diagnose/release_worker.py) | 配置服务进程，在 worker 里接入算子、分层卸载和并行逻辑 |
| Python/Triton 内核 | [`h3_qk_fused.py`](../scripts/diagnose/h3_qk_fused.py) · [`h3_attn_layout.py`](../scripts/diagnose/h3_attn_layout.py) | Q/K 归一化与旋转位置编码、注意力前后处理和布局转换，包含 `@triton.jit` 内核实现 |
| Ascend C 稠密注意力 | [Bc40 完整差异](../scripts/bc40/laser-bc40-from-factory.patch) · [对角流水差异](../scripts/laser_diag/laser.patch) | Bc40 涉及 `CubeForward.h`、`VectorForward.h` 和 `laser_attention.cpp`。另一份补丁单独展示两个头文件中的搬运和向量同步改动 |
| 张量并行通信 | [`sp176_ops.py`](../scripts/diagnose/sp176/sp176_ops.py) · [`sp218_ops.py`](../scripts/diagnose/sp218/sp218_ops.py) | 负责切分、调度和回退，调用 `torch_npu` 提供的 MatMul+ReduceScatter 和 AllGather+MatMul |
| vLLM-Omni 集成差异 | [VAE FP32 保留补丁](../patches/vllm-omni/fp32-vae-eager.patch) · [隔离引擎准备](../scripts/prepare_release_engine.py) | 在固定版本引擎上应用 Python 差异，复现模型加载和运行行为 |
| 独立实验 | [四类 Labs](../labs/README.md) · [实测脚本与数据](../benchmarks/README.md) | AdaLN、双芯共载、融合扫描、共享内存的独立入口和可复查样本 |

## 查看完整的 Ascend C 差异与重建

- [MindIE-SD #1148 的文件改动](https://gitcode.com/Ascend/MindIE-SD/pull/1148/diffs) 展示了 `CubeForward.h` 和 `VectorForward.h` 的流水同步改动。实测对应 `f805ac2`。
- [MindIE-SD #1150 的文件改动](https://gitcode.com/Ascend/MindIE-SD/pull/1150/diffs) 展示了 `VectorForward.h` 的 64-lane 掩码修复及回归用例。对应版本为 `08e3a505`。
- [vLLM-Omni #12345 的文件改动](https://github.com/vllm-project/vllm-omni/pull/12345/files) 展示的是 Python/Triton 联合算子。[vLLM-Omni #12346 的文件改动](https://github.com/vllm-project/vllm-omni/pull/12346/files) 展示的是 Python 加载器和存储复用实现。

上游 PR 的补丁和比赛交付补丁各有基线。默认启动时，[Bc40 加载脚本](../scripts/bc40/activate.sh)选择仓内的预编译 `.o`。重建 `17fb518` 的 Bc40 时，[重建脚本](../scripts/bc40/rebuild.sh)将指定 A3 镜像中 MindIE-SD 的基础源码复制到新目录，校验哈希、应用补丁，再编译并与仓内对象比较。本版补丁的 SHA-256 为 `dcddaa27f259c9058015eb3cb4a2b0939e5843f242e0dba0c96f3a20f5fd8a9f`，封板目录的 `source-sha256.json` 记录了另一份候选补丁。

两套内核补丁、重建脚本和对象的组件许可见[许可证说明](licenses.md)。[服务复现说明](reproduction.md)记录了镜像、模型权重与资源档位的要求。
