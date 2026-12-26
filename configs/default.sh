# 当前选定的服务参数（由 start.sh 载入）：DiT TP2 + TE TP2 + 仅 TE 卸载 + VAE tile256。
# 拓扑：WORLD=2、DiT TP=2、SP=1、DP=1、TE TP=2。
# 推理期默认优化（VAE tile batch32 / 注意力融合 / QK 融合 / TE 常驻 32 层 / 64 GiB 内存方案）见 start.sh 与 README.md。
# 启动前可用 scripts/validate_topology.py configs/default.sh --expect tp2 核验拓扑。

PORT=18089
SERVE_ARGS=(
    --num-gpus 2
    --tensor-parallel-size 2
    --usp 1
    --ring 1
    --data-parallel-size 1
    --text-encoder-tp-size 2
    --diffusion-offload-config '{"mode":"layer","components":["text_encoder"]}'
    --vae-parallel-mode tile
    --vae-use-tiling
    --vae-patch-parallel-size 2
    --diffusion-attention-backend FLASH_ATTN
    --disable-multithread-weight-load
    --init-timeout 3600
    --stage-init-timeout 3600
)
