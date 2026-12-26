#!/bin/bash
# MiniMax-H3-Image 昇腾 A3 文生图服务唯一启动入口。
# 评测环境: 权重由平台预置在 /home/model_weights/MiniMax-H3-Image，直接 ./start.sh；
#           官方评测通过 --model-dir 传入模型目录。
# 开发环境: 权重在 ./local/weights/MiniMax-H3-Image 时自动使用；也可用 MODEL_PATH 覆盖。
# 服务模型名统一为 MiniMax-H3-Image(评测请求 model 字段须使用同名)。
#
# 模型目录优先级(高到低):
#   1. --model-dir DIR / --model-dir=DIR (命令行，最高)
#   2. MODEL_PATH 环境变量(显式开发环境变量)
#   3. /home/model_weights/MiniMax-H3-Image，否则回退 local/weights/MiniMax-H3-Image
# 端口优先级: --port PORT / --port=PORT > 配置文件 PORT。
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ---- 运行环境(先于一切检查，保证后续步骤不受沙箱注入影响) ----
# 过滤开发代理沙箱注入的 .trae 库路径(其中旧版 libsqlite3 会使 torch_npu 导入失败)。
# 评测环境没有该注入: 变量未设置或过滤后为空时直接跳过，不会报错退出。
if [ -n "${LD_LIBRARY_PATH:-}" ]; then
    CLEAN_LD=$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '\.trae' | grep -v '^$' | paste -sd: || true)
    if [ -n "$CLEAN_LD" ]; then
        export LD_LIBRARY_PATH="$CLEAN_LD"
    else
        unset LD_LIBRARY_PATH
    fi
fi

# ---- 线程与异步下发(先于任何 Python 调用, 强制覆写外部环境变量) ----
# 官方容器可能预置 OMP/BLAS 线程数或同步下发开关, 这里一律覆写为提交配方:
# 8 核下 OpenMP/BLAS 单线程最快且加载期主机内存峰值最低(比 4 线程快约 1 s、低约 4 GiB);
# OMP_WAIT_POLICY=PASSIVE 避免忙等占满 CPU; ASCEND_LAUNCH_BLOCKING=0 + TASK_QUEUE_ENABLE=1 为异步下发。
# 需要调整线程数时用 H3_OMP_THREADS / H3_BLAS_THREADS, 不要依赖外部 OMP_NUM_THREADS。
export OMP_NUM_THREADS="${H3_OMP_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${H3_BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${H3_BLAS_THREADS:-1}"
export NUMEXPR_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
export ASCEND_LAUNCH_BLOCKING=0
export TASK_QUEUE_ENABLE=1
echo "H3_ENV OMP_NUM_THREADS=${OMP_NUM_THREADS} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS} MKL_NUM_THREADS=${MKL_NUM_THREADS} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS} OMP_WAIT_POLICY=${OMP_WAIT_POLICY} ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING} TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE}"

usage() {
    cat <<'EOF'
用法: ./start.sh [选项]

选项:
  --model-dir DIR    模型目录(优先于 MODEL_PATH 环境变量与默认路径)
  --port PORT        服务端口(优先于配置文件 PORT)
  --config NAME      配置名(默认 default，对应 configs/NAME.sh)
  -h, --help         显示帮助并退出(不加载模型、不初始化 NPU)

模型目录优先级: --model-dir > MODEL_PATH
              > /home/model_weights/MiniMax-H3-Image
              > local/weights/MiniMax-H3-Image。
EOF
}

# ---- 参数解析 ----
MODEL_DIR_ARG=""
PORT_ARG=""
CONFIG=${CONFIG:-default}
MODEL_PATH_ENV="${MODEL_PATH:-}"   # 显式开发环境变量(命令行 --model-dir 会覆盖它)
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --model-dir)
            if [ $# -lt 2 ]; then echo "错误: --model-dir 缺少参数" >&2; exit 1; fi
            if [ -z "$2" ]; then echo "错误: --model-dir 不能为空" >&2; exit 1; fi
            MODEL_DIR_ARG="$2"; shift 2 ;;
        --model-dir=*)
            MODEL_DIR_ARG="${1#--model-dir=}"
            if [ -z "$MODEL_DIR_ARG" ]; then echo "错误: --model-dir 不能为空" >&2; exit 1; fi
            shift ;;
        --port)
            if [ $# -lt 2 ]; then echo "错误: --port 缺少参数" >&2; exit 1; fi
            PORT_ARG="$2"; shift 2 ;;
        --port=*)
            PORT_ARG="${1#--port=}"
            if [ -z "$PORT_ARG" ]; then echo "错误: --port 不能为空" >&2; exit 1; fi
            shift ;;
        --config)
            if [ $# -lt 2 ]; then echo "错误: --config 缺少参数" >&2; exit 1; fi
            CONFIG="$2"; shift 2 ;;
        --config=*)
            CONFIG="${1#--config=}"
            if [ -z "$CONFIG" ]; then echo "错误: --config 不能为空" >&2; exit 1; fi
            shift ;;
        *)
            echo "错误: 未知参数 $1" >&2
            usage >&2
            exit 1 ;;
    esac
done

# ---- 当前选定配置 ----
if [ ! -f "${SCRIPT_DIR}/configs/${CONFIG}.sh" ]; then
    echo "错误: 配置 configs/${CONFIG}.sh 不存在" >&2
    exit 1
fi
# shellcheck source=configs/default.sh
source "${SCRIPT_DIR}/configs/${CONFIG}.sh"

# ---- 端口(CLI 覆盖配置) ----
if [ -n "$PORT_ARG" ]; then
    PORT="$PORT_ARG"
fi

# ---- 模型路径(优先级: CLI > 显式环境变量 > 默认) ----
if [ -n "$MODEL_DIR_ARG" ]; then
    MODEL_PATH="$MODEL_DIR_ARG"
elif [ -n "$MODEL_PATH_ENV" ]; then
    MODEL_PATH="$MODEL_PATH_ENV"
else
    MODEL_PATH=/home/model_weights/MiniMax-H3-Image
    if [ ! -d "$MODEL_PATH" ] && [ -d "${SCRIPT_DIR}/local/weights/MiniMax-H3-Image" ]; then
        MODEL_PATH="${SCRIPT_DIR}/local/weights/MiniMax-H3-Image"
    fi
fi

# 模型目录缺失或缺少 model_index.json 时明确失败，不静默回退。
if [ ! -d "$MODEL_PATH" ]; then
    echo "错误: 模型目录 ${MODEL_PATH} 不存在(权重准备见 操作清单.md)" >&2
    exit 1
fi
if [ ! -f "${MODEL_PATH}/model_index.json" ]; then
    echo "错误: ${MODEL_PATH} 下没有 model_index.json，请先准备权重(见 操作清单.md)" >&2
    exit 1
fi

# Python 解释器: 优先镜像内固定路径, 不存在时回退 PATH 中的 python3。
if [ -z "${H3_PYTHON:-}" ]; then
    if [ -x /usr/local/python3.12.16/bin/python3 ]; then
        H3_PYTHON=/usr/local/python3.12.16/bin/python3
    else
        H3_PYTHON=$(command -v python3)
    fi
fi

# 打印进程实际生效的 torch 线程数与 CPU 亲和核数(与上方 H3_ENV 行一起留档, 便于核对容器配额)。
"$H3_PYTHON" - <<'PY' || echo "H3_ENV_WARN 无法读取 torch 线程数/亲和核数"
import os

import torch

print(f"H3_ENV torch_threads={torch.get_num_threads()} affinity_cpus={len(os.sched_getaffinity(0))}", flush=True)
PY

# Default submission runtime: rebuild the audited FP32 VAE patch without changing the image installation.
VLLM_COMMAND=(vllm)
# H3_DIT_PP2 / H3_STAGE_OVERLAP 只在下方"默认配置 + release worker"分支里接线; 其他入口(实验引擎、其他配置)不会成批下发,
# 开关会被静默忽略, 所以拒绝启动。两个开关都会替换流水线的批前向, 不能同时开启。
# 两个开关都默认关闭(DiT 张量并行 TP=2); 未显式设置时按关闭处理。
if [ "${H3_DIT_PP2:-0}" = 1 ] && [ "${H3_STAGE_OVERLAP:-0}" = 1 ]; then
    echo "错误: H3_DIT_PP2 与 H3_STAGE_OVERLAP 不能同时开启" >&2
    exit 1
fi
if [ "${H3_DIT_PP2:-0}" = 1 ] || [ "${H3_STAGE_OVERLAP:-0}" = 1 ]; then
    if [ -n "${H3_ENGINE_DIR:-}" ] || [ "$CONFIG" != default ]; then
        echo "错误: H3_DIT_PP2 / H3_STAGE_OVERLAP 只支持 CONFIG=default 与 release_worker 扩展(不支持 H3_ENGINE_DIR)" >&2
        exit 1
    fi
fi
# H3_DIT_NPUGRAPH=1(DiT block 循环 NPUGraph 原型)同样只在下方"默认配置 + release worker"分支里接线, 其他入口会静默忽略开关,
# 所以拒绝启动。它与 H3_DIT_PP2(没有 50 层循环)和 H3_STAGE_OVERLAP(侧流与图内通信交错未验证)互斥; 需要 H3_NO_PROJ_SYNC=1
# (循环内不能有投影缓存的主机同步)、H3_NO_MOD_ALLGATHER=0(与合并调制投影 AllGather 的组合未单独验证)与 H3_MEM=1
# (显存门按 H3_MEM 日志的 torch 口径判定)。H3_NO_PROJ_SYNC / H3_NO_MOD_ALLGATHER / H3_MEM 的
# 默认值在下方才导出, 这里按同一默认值判断。ASCEND_LAUNCH_BLOCKING=0 / TASK_QUEUE_ENABLE=1 已在文件开头强制覆写
# (同步下发与图捕获不兼容), 这里不再检查。启动前清空上一次运行留下的 rank 失败标记(看门狗按标记文件判断对端是否在捕获/回放中失败)。
if [ "${H3_DIT_NPUGRAPH:-0}" = 1 ]; then
    if [ "${H3_DIT_PP2:-0}" = 1 ] || [ "${H3_STAGE_OVERLAP:-0}" = 1 ]; then
        echo "错误: H3_DIT_NPUGRAPH 与 H3_DIT_PP2 / H3_STAGE_OVERLAP 不能同时开启" >&2
        exit 1
    fi
    if [ -n "${H3_ENGINE_DIR:-}" ] || [ "$CONFIG" != default ] \
        || [ "${H3_WORKER_EXT:-scripts.diagnose.release_worker.ReleaseWorkerExtension}" != scripts.diagnose.release_worker.ReleaseWorkerExtension ]; then
        echo "错误: H3_DIT_NPUGRAPH=1 只支持 CONFIG=default 与 release_worker 扩展(不支持 H3_ENGINE_DIR)" >&2
        exit 1
    fi
    if [ "${H3_NO_PROJ_SYNC:-1}" != 1 ]; then
        echo "错误: H3_DIT_NPUGRAPH=1 需要 H3_NO_PROJ_SYNC=1(DiT block 循环内不能有投影缓存的主机同步)" >&2
        exit 1
    fi
    if [ "${H3_NO_MOD_ALLGATHER:-0}" != 0 ]; then
        echo "错误: H3_DIT_NPUGRAPH=1 需要 H3_NO_MOD_ALLGATHER=0(合并调制投影 AllGather 与图捕获的组合未单独验证)" >&2
        exit 1
    fi
    if [ "${H3_MEM:-1}" != 1 ]; then
        echo "错误: H3_DIT_NPUGRAPH=1 需要 H3_MEM=1(显存门按 H3_MEM 日志的 torch 口径判定)" >&2
        exit 1
    fi
    H3_NPUGRAPH_FAILDIR="${H3_DIT_NPUGRAPH_FAILDIR:-${SCRIPT_DIR}/local/runs/h3-npugraph}"
    if ! mkdir -p "${H3_NPUGRAPH_FAILDIR}" || ! rm -f "${H3_NPUGRAPH_FAILDIR}"/rank*.failed; then
        echo "错误: 无法清空 H3_DIT_NPUGRAPH_FAILDIR=${H3_NPUGRAPH_FAILDIR} 下的旧失败标记" >&2
        exit 1
    fi
    echo "DiT NPUGraph 原型已启用: 失败标记目录 ${H3_NPUGRAPH_FAILDIR}(已清空旧标记)"
fi
if [ -n "${H3_ENGINE_DIR:-}" ]; then
    # 实验入口: 使用指定引擎目录替代 release 引擎(开发实验用，非提交路径)。
    export PYTHONPATH="${H3_ENGINE_DIR}:${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
    VLLM_COMMAND=("$H3_PYTHON" "$(command -v vllm)")
    export H3_EXP016_TILE_GRAPH=0 H3_EXP016_STREAMS=1 H3_TORCHAIR_MLP=0
    export VLLM_OMNI_MINIMAX_H3_LASER_QK_FOLD=0 VLLM_OMNI_MINIMAX_H3_LASER_V_FOLD=0
    SERVE_ARGS+=(--enforce-eager)
    echo "运行引擎(实验): ${H3_ENGINE_DIR}"
elif [ "$CONFIG" = default ] || [ "$CONFIG" = dit-probe ]; then
    RELEASE_ENGINE=$("$H3_PYTHON" "${SCRIPT_DIR}/scripts/prepare_release_engine.py")
    export PYTHONPATH="${RELEASE_ENGINE}:${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
    "$H3_PYTHON" "${SCRIPT_DIR}/scripts/prepare_release_engine.py" --check-import "$RELEASE_ENGINE"
    export H3_EXP016_TILE_GRAPH=0 H3_EXP016_STREAMS=1 H3_TORCHAIR_MLP=0
    export VLLM_OMNI_MINIMAX_H3_LASER_QK_FOLD=0 VLLM_OMNI_MINIMAX_H3_LASER_V_FOLD=0
    if [ "$CONFIG" = default ]; then
        # 提交路径不含任何量化: DiT/TE 纯 BF16(逐位对齐出厂权重), VAE FP32 master + BF16 autocast。
        # + VAE 单次 decode 内的 autocast BF16 转换缓存(逐位无损, 退出即释放)
        # + VAE 分块沿 batch 维合批解码(每块仍完整解码并按 64px 重叠混合)。
        # 主机内存: DiT 权重直接建在 NPU、TE 卸载块权重直接流入 pinned 缓冲, 消除加载期 CPU 副本;
        # 语言模型前 32 个块常驻 HBM, 其余卸载(减少锁页内存占用, 数值不变; 开发机 8 核实测: 加载完成后 torch 口径 HBM
        # 在 32 个块常驻时约 48.1 GiB、24 个块常驻时约 44.4 GiB)。
        export H3_VAE_AUTOCAST_CACHE="${H3_VAE_AUTOCAST_CACHE:-1}"
        export H3_VAE_TILE_BATCH="${H3_VAE_TILE_BATCH:-32}"
        export H3_DIT_DIRECT_NPU="${H3_DIT_DIRECT_NPU:-1}" H3_TE_PREBIND_PINNED="${H3_TE_PREBIND_PINNED:-1}"
        export H3_TE_RESIDENT_LAYERS="${H3_TE_RESIDENT_LAYERS:-32}" H3_MEM="${H3_MEM:-1}"
        # 注意力前后处理: Triton 布局内核 + 对有效长度直接调用 laser 内核(有效行输出与出厂路径逐位相等)。
        export H3_ATTN_FUSED_PREPOST="${H3_ATTN_FUSED_PREPOST:-1}"
        # Q/K RMSNorm+RoPE: 每个 DiT block 的 q/k 各由一个 Triton 内核完成(输出与出厂算子链逐位相同)。
        export H3_QK_FUSED="${H3_QK_FUSED:-1}"
        # 投影缓存: 每层直接重算，去掉 ExactProjectionCache 每块一次 AllReduce 加 .item() 的主机同步
        # (输出与原路径逐位相同; H3_NO_PROJ_SYNC=0 恢复出厂路径)。
        export H3_NO_PROJ_SYNC="${H3_NO_PROJ_SYNC:-1}"
        # 调制投影: 50 个 block 的本地投影结果堆成一个张量, 每步只做 1 次 AllGather(原为每个 block 一次, 每张图约 300 次);
        # 本地 GEMM 与原路径相同, 输出逐位相同, 见 scripts/diagnose/h3_mod_allgather.py。H3_NO_MOD_ALLGATHER=0 恢复原路径。
        export H3_NO_MOD_ALLGATHER="${H3_NO_MOD_ALLGATHER:-1}"
        # DiT 层流水并行(PP=2, 可选): rank 0 常驻块 0..24、rank 1 常驻块 25..49, 每块满宽计算, 去掉 DiT 的 AllReduce;
        # 默认 0 即 DiT 张量并行(TP=2); H3_DIT_PP2=1 开启, 见 scripts/diagnose/h3_dit_pp2.py。
        export H3_DIT_PP2="${H3_DIT_PP2:-0}" H3_PP2_WAVE="${H3_PP2_WAVE:-5}" H3_PP2_FILL_MS="${H3_PP2_FILL_MS:-2000}"
        # 请求级阶段重叠原型(下一请求的文本编码与上一请求的 VAE 解码重叠): 默认 0; 见 scripts/diagnose/h3_stage_overlap.py。
        export H3_STAGE_OVERLAP="${H3_STAGE_OVERLAP:-0}"
        # 归一化内核分段访存(rms_norm_indexed_scale_shift 的逐元素部分按 4096+1024+256 分段, 行内平方和不变):
        # 默认开启; 输出与出厂内核逐位相同, 见 scripts/diagnose/h3_norm_opt.py。
        export H3_NORM_OPT="${H3_NORM_OPT:-1}"
        # DiT block 循环 NPUGraph 原型(按输入形状逐形状精确捕获, 失败整组退出): 默认 0; 见 scripts/diagnose/h3_dit_npugraph.py。
        # 失败标记目录默认 local/runs/h3-npugraph(start.sh 启动时清空旧标记, worker 写标记前会再建目录)。
        export H3_DIT_NPUGRAPH="${H3_DIT_NPUGRAPH:-0}"
        export H3_DIT_NPUGRAPH_FAILDIR="${H3_DIT_NPUGRAPH_FAILDIR:-${SCRIPT_DIR}/local/runs/h3-npugraph}"
        # H3_WORKER_EXT: 开发诊断用, 换成其他 worker extension(如块内打点 worker); 提交路径保持默认值。
        SERVE_ARGS+=(--enforce-eager --stage-overrides "{\"0\":{\"worker_extension_cls\":\"${H3_WORKER_EXT:-scripts.diagnose.release_worker.ReleaseWorkerExtension}\"}}")
        # 双芯 TP2 eager 路径的权重加载和 FC2 通信重叠。
        export H3_CROSS_GATE=0
        if [[ "$H3_DIT_PP2" = 0 && "$H3_DIT_NPUGRAPH" = 0 && "$H3_STAGE_OVERLAP" = 0 ]]; then
            export H3_TP_OVERLAP="${H3_TP_OVERLAP:-1}"
            export H3_OUT_OVERLAP="${H3_OUT_OVERLAP:-1}"
            export H3_COLUMN_ROWS="${H3_COLUMN_ROWS:-1}"
            export H3_DIT_NZ="${H3_DIT_NZ:-1}"
            export H3_NZ_SCHEDULE="${H3_NZ_SCHEDULE:-1}"
            export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}"
            export CANN_KNOWLEDGE_BANK_PROCESS_NUM="${CANN_KNOWLEDGE_BANK_PROCESS_NUM:-1}"
            if [[ "$H3_TE_PREBIND_PINNED" = 1 && "$H3_TE_RESIDENT_LAYERS" = 32 ]]; then
                export H3_TE_EARLY_DEVICE="${H3_TE_EARLY_DEVICE:-1}"
            fi
        fi
        export H3_TP_OVERLAP_SPLIT="${H3_TP_OVERLAP_SPLIT:-12288}"
        export H3_TP_OVERLAP_MIN_SECOND="${H3_TP_OVERLAP_MIN_SECOND:-4096}"
        echo "H3_LOAD_FC2 early=${H3_TE_EARLY_DEVICE:-0} overlap=${H3_TP_OVERLAP:-0} split=$H3_TP_OVERLAP_SPLIT min_second=$H3_TP_OVERLAP_MIN_SECOND cross_gate=$H3_CROSS_GATE"
        echo "运行引擎: ${RELEASE_ENGINE}; VAE FP32 master; eager; tile256 batch=${H3_VAE_TILE_BATCH}; te_resident=${H3_TE_RESIDENT_LAYERS}; attn_prepost=${H3_ATTN_FUSED_PREPOST}; qk_fused=${H3_QK_FUSED}; proj_sync_off=${H3_NO_PROJ_SYNC}; mod_allgather_off=${H3_NO_MOD_ALLGATHER}; pp2=${H3_DIT_PP2}; overlap=${H3_STAGE_OVERLAP}; norm_opt=${H3_NORM_OPT}; dit_npugraph=${H3_DIT_NPUGRAPH}"
    else
        echo "运行引擎: ${RELEASE_ENGINE}; VAE FP32 master; eager; tile256"
    fi
    VLLM_COMMAND=("$H3_PYTHON" "$(command -v vllm)")
    # 模型名多别名: 生成接口接受全部 --served-model-name 别名(不改引擎安装); H3_SERVED_ALIASES=0 关闭。
    if [ "${H3_SERVED_ALIASES:-1}" = 1 ] && [ -f "${SCRIPT_DIR}/scripts/served_model_aliases.py" ]; then
        VLLM_COMMAND=("$H3_PYTHON" "${SCRIPT_DIR}/scripts/served_model_aliases.py" "$(command -v vllm)")
    fi
    # H3_DIT_PP2=1: DiT 层流水并行, 引擎按批下发请求(--max-num-seqs 取 H3_PP2_WAVE); 默认 0 时不改任何参数。
    if [ "${H3_DIT_PP2:-0}" = 1 ]; then
        # 只有默认配置的 release worker 会给 DiT 按流水级武装; 其他入口下成批下发必然失败, 所以拒绝启动。
        if [ "$CONFIG" != default ] || [ "${H3_WORKER_EXT:-scripts.diagnose.release_worker.ReleaseWorkerExtension}" != scripts.diagnose.release_worker.ReleaseWorkerExtension ]; then
            echo "错误: H3_DIT_PP2=1 只支持 CONFIG=default 与 release_worker 扩展" >&2
            exit 1
        fi
        SERVE_ARGS+=(--max-num-seqs "${H3_PP2_WAVE:-5}")
        VLLM_COMMAND=("$H3_PYTHON" "${SCRIPT_DIR}/scripts/diagnose/h3_dit_pp2_server.py" "$(command -v vllm)")
        echo "运行引擎: DiT PP=2 流水并行已启用 (wave=${H3_PP2_WAVE:-5}, fill_ms=${H3_PP2_FILL_MS:-2000})"
    fi
    # H3_STAGE_OVERLAP=1: 请求级阶段重叠原型, 引擎每波最多下发 2 个请求(--max-num-seqs 2); 默认 0 不改任何参数。
    if [ "${H3_STAGE_OVERLAP:-0}" = 1 ]; then
        # 只有默认配置的 release worker 会给流水线装上重叠前向; 其他入口下成批下发必然失败, 所以拒绝启动。
        if [ "$CONFIG" != default ] || [ "${H3_WORKER_EXT:-scripts.diagnose.release_worker.ReleaseWorkerExtension}" != scripts.diagnose.release_worker.ReleaseWorkerExtension ]; then
            echo "错误: H3_STAGE_OVERLAP=1 只支持 CONFIG=default 与 release_worker 扩展" >&2
            exit 1
        fi
        SERVE_ARGS+=(--max-num-seqs 2)
        VLLM_COMMAND=("$H3_PYTHON" "${SCRIPT_DIR}/scripts/diagnose/h3_dit_pp2_server.py" "$(command -v vllm)")
        echo "运行引擎: 请求级阶段重叠原型已启用 (max_num_seqs=2)"
    fi
fi

# NPU 环境变量(依据 vllm-omni Atlas 800I A3 官方配方)
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# 限制 glibc 每线程 arena 数量, 降低多线程加载时的主机内存碎片与峰值。
export MALLOC_ARENA_MAX=2
export H3_LASER_DIAG="${H3_LASER_DIAG:-0}"
export H3_SP176="${H3_SP176:-1}"
if [[ "$H3_SP176" == 1 && "$H3_LASER_DIAG" == 1 ]]; then
    echo "H3_SP176 and H3_LASER_DIAG cannot be enabled together" >&2
    exit 64
fi
# Independent Bc40 selection; the old diagnostic switch still selects147.
if [[ "${H3_LASER_DIAG:-0}" == 1 ]]; then
    export H3_BC40="${H3_BC40:-0}"
else
    export H3_BC40="${H3_BC40:-1}"
fi
if [[ "$H3_BC40" == 1 && "$H3_LASER_DIAG" == 1 ]]; then
    echo "H3_BC40 and H3_LASER_DIAG cannot be enabled together" >&2
    exit 64
fi
if [[ "$H3_BC40" == 1 ]]; then
    H3_BC40_HOME="$SCRIPT_DIR/scripts/bc40"
    if [[ -r "$H3_BC40_HOME/activate.sh" && -r "$H3_BC40_HOME/select_bc40.py" ]]; then
        source "$H3_BC40_HOME/activate.sh"
    else
        echo "H3_BC40 factory fallback: missing loader" >&2
    fi
fi
# Optional, before any code imports MindIE-SD. Keep the stock image untouched.
if [[ "${H3_LASER_DIAG:-0}" == 1 ]]; then
    H3_LASER_HOME="$SCRIPT_DIR/scripts/laser_diag"
    H3_LASER_TMP="${TMPDIR:-/tmp}"
    if [[ -r "$H3_LASER_HOME/activate.sh" && -r "$H3_LASER_HOME/select_laser.py" ]]; then
        source "$H3_LASER_HOME/activate.sh"
    else
        echo "H3_LASER_DIAG factory fallback: missing loader" >&2
    fi
fi
export MINDIE_SD_FA_TYPE="ascend_laser_attention"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

if [[ "${H3_NFS220:-1}" == 1 ]]; then
    NFS220_HOME="$SCRIPT_DIR/scripts/diagnose"
    export H3_NFS220_READY=0
    if [[ -r "$NFS220_HOME/nfs220_probe.py" && -r "$NFS220_HOME/nfs220_hook.py" && -r "$NFS220_HOME/nfs220.py" && -r "$NFS220_HOME/nfs220_sync.py" && -r "$NFS220_HOME/nfs220_hints.py" ]] &&
       ready=$("$H3_PYTHON" -B "$NFS220_HOME/nfs220_probe.py" "$MODEL_PATH") && [[ "$ready" == 1 ]]; then
        if [[ "${H3_LOAD_STAGGER:-0}" == 1 || "${H3_DIT_PP2:-0}" == 1 ]]; then
            echo 'NFS220 conflicts with stagger/PP2' >&2
            exit 64
        fi
        if [[ " ${SERVE_ARGS[*]} " != *" --disable-multithread-weight-load "* ]]; then
            echo 'NFS220 requires disable-multithread-weight-load' >&2
            exit 64
        fi
        export H3_NFS220=1
        export H3_NFS220_DROP="${H3_NFS220_DROP:-1}"
        export H3_NFS220_READY=1
    else
        export H3_NFS220=0
        echo 'NFS220 common factory fallback: source/mount/manifest probe' >&2
    fi
fi

echo "启动 MiniMax-H3-Image 服务: model=${MODEL_PATH} config=${CONFIG} port=${PORT}"
exec "${VLLM_COMMAND[@]}" serve "${MODEL_PATH}" \
    --omni \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --trust-remote-code \
    --served-model-name "${MODEL_PATH}" MiniMax-H3-Image MiniMaxAI/MiniMax-H3-Image \
    "${SERVE_ARGS[@]}"
