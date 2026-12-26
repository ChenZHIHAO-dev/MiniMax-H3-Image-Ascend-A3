# 服务架构与执行路径

下图按封存正式入口与报告描述，不把未发布原型作为默认链路。

```mermaid
flowchart TD
    Request[HTTP prompt / seed / 4096x4096 / 6 steps] --> API[vLLM-Omni OpenAI image API]
    Entry[start.sh] --> Prepare[固定引擎指纹与隔离补丁]
    Prepare --> API
    API --> Workers[双 rank TP2 workers]
    Weights[原始 safetensors 权重] --> Load[NFS 条件同序分片加载 / XFS 原加载器]
    Load --> TE[TE TP2 / BF16 / 分层卸载]
    Workers --> TE
    TE --> DiT[DiT TP2 / 六步稠密去噪]
    DiT --> SP[残差序列分片与按档位选择通信融合]
    SP --> Attn[QK Norm-RoPE / 稠密 Laser Bc40 / 布局融合]
    Attn --> DiT
    DiT --> VAE[VAE FP32 master / BF16 autocast / tile256 batch32]
    VAE --> Output[PNG / Base64 / HTTP 响应]
    Guard[双 rank 设备和形状守卫] -.-> SP
    Guard -.-> Attn
```

`start.sh` 是正式服务入口：准备固定版本隔离引擎、设置运行参数并启动 API；`scripts/prepare_release_engine.py` 对固定引擎和 FP32 VAE 补丁进行核验。模型输入保持原 prompt/seed、完整六步和输出规格。`H3_SP176` 控制残差分片；`H3_AGMM218=auto` 按双 rank 物理核数选择融合通信；`H3_BC40` 控制稠密注意力；`H3_NFS220` 自动识别文件系统。同一 9382 上的 20/40 流限制实验是独立实验条件，不能仅用 auto 物理识别来复现，必须核对服务实际计算流限制。

DiT 与 TE 原始 BF16 权重不做量化；VAE 保留 FP32 master，临时 BF16 autocast 副本仅在解码调用范围存在。Q/K 融合的局部等价性与最终残差分片的输出差异分别检查。服务吞吐计时跨越排队、编码、去噪、解码与响应；单 kernel 计时不替代端到端结果。

本次发布副本保留上述正式入口、默认配置与对应模块的原始字节，文件指纹见 `source-manifest.json`。工具客户端与流限制实验补丁另注明实验归档来源。
