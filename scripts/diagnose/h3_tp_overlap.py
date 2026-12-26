"""H3_TP_OVERLAP=1 (默认 0): MLP 的 fc2 沿 M 维切成两块, 第一块的 AllReduce 与第二块的 GEMM 重叠。

服务里每个 DiT 块的 MLP = fc1(列并行) -> SiluAndMul -> fc2(RowParallelLinear, reduce_results=True, 无 bias),
fc2 之后对 [M, 5376] 的本卡部分做一次同步 AllReduce。开启后 MiniMaxH3MLP.forward 改为:
  1. 第一块 hidden[:first] 的 GEMM 直接写入预分配输出 out[:first];
  2. 对 out[:first] 发起异步 AllReduce(torch_npu 的 HCCL 在自己独立的运行时流上执行, 与发起它的流无关);
  3. 第二块 hidden[first:] 的 GEMM 写入 out[first:](计算流, 与 AllReduce 同时进行);
  4. work.wait() 让计算流等待 AllReduce1 完成, 再对 out[first:] 做同步 AllReduce。
AllReduce2 不会早于 AllReduce1: 两者在同一个通信域里按发起次序执行。按 torch_npu 头文件的语义(HCCL 在独立运行时流上
执行, WorkHCCL::wait() 让当前流等待), 异步 AllReduce 从计算流发起即可与第二块的 GEMM 并行, 不需要另开通信流;
微基准 exp-099 保留"通信流上下文里发起"的版本作为对照。
两个 rank 用同一条规则(first 只由 M 与环境变量决定), 同一通信域上两次 AllReduce 的发起与执行次序在两个 rank 上
完全一致; 不满足条件时两个 rank 都走引擎原路径。PP=2(H3_DIT_PP2=1)下 fc2 的 tp_size=1, 自动拒绝;
与 H3_DIT_NPUGRAPH=1 互斥(图捕获内不能有异步集合通信与流等待)。

数值: 每块 GEMM 的 K 维完整, 累加与整块 GEMM 相同; TP=2 时每行的 AllReduce 就是两个 bf16 值相加,
分块不改变任何一行的加法。但 GEMM 内核按 M 选择: 单卡扫描(fc2 形状 K=7168、N=5376, 2026-12-14)表明行数
>= 1024 的子块 GEMM 与整块 F.linear 逐位一致, 行数 <= 512 的子块走另一个内核, 结果不同。所以第二块至少要有
H3_TP_OVERLAP_MIN_SECOND 行(默认 4096, 为测得下限的 4 倍), 不足则该 M 整块走引擎路径。
安装时用与 rank 无关的输入在真实的 fc2 上核对(不涉及集合通信): 分块直写(两次 mm 写入同一缓冲的前后两段,
M = SPLIT + MIN_SECOND 与 16528 即 4K 请求)与整块直写(mm out=, M = 256)都与引擎 quant_method.apply
逐位一致, 两个 rank 对结果投票, 任一 rank 不一致或探针出错则两个 rank 一起不装("H3_TP_OVERLAP rank=<n> DISABLED ...")。
"逐位一致"是经验结论: 它由安装探针在每次加载时按实际的 fc2 核对, 只覆盖上述三组形状; 其它 M 没有单独核对过。
(2026-12-14 首次服务验收时, 探针在 8192 + 128 的形状上判为不一致而拒绝安装, 原因就是上述内核选择。)

H3_TP_OVERLAP_SPLIT: 第一块的最大行数(默认 8192, 向下取 128 的倍数); 余下行为第二块,
M 不足 SPLIT + MIN_SECOND 或 hidden 不是二维时整块走引擎路径。H3_SYNC_AUDIT 直接包装 torch.distributed.all_reduce,
所以分块的两次 AllReduce 都会被记下: 每个 fc2 由 1 条变 2 条, 异步那条计入该调用点的 async 次数,
其 wait_ms 只累计主机发起时间(不记 work.wait()), 不含设备上的通信耗时。与 H3_STAGE_OVERLAP 的组合没有测过。
"""
import os
import types

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_tp_group

_NAME = "vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks"
_ALIGN = 128
_DEFAULT_SPLIT = 8192
_MIN_CHUNK = 4096
_MIN_SECOND = 4096  # 第二块最少行数: 测得子块 GEMM >= 1024 行才与整块逐位一致, 取 4 倍余量
_PROBE_ROWS = 16528  # 4K 请求的 M(与微基准 exp-099 的 ROWS 相同): 按实际分块核对


def _split() -> int:
    raw = int(os.environ.get("H3_TP_OVERLAP_SPLIT", str(_DEFAULT_SPLIT)))
    return max(_MIN_CHUNK, raw // _ALIGN * _ALIGN)


def _min_second() -> int:
    raw = int(os.environ.get("H3_TP_OVERLAP_MIN_SECOND", str(_MIN_SECOND)))
    return max(_MIN_CHUNK, raw // _ALIGN * _ALIGN)


def split_rows(rows: int, split: int, min_second: int = _MIN_SECOND) -> int:
    """第一块的行数(128 对齐); 0 表示该 M 不分块, 走引擎路径(第二块不足 min_second 行时 GEMM 内核会变)。"""
    if rows < split + min_second:
        return 0
    return split


def _overlap_forward(self, x, plan=None, record=None):
    hidden, _ = self.fc1(x)
    hidden = self.act_fn(hidden)
    split, min_second = plan if plan is not None else (_split(), _min_second())
    first = split_rows(hidden.shape[0], split, min_second) if hidden.dim() == 2 else 0
    if not first:
        out, _ = self.fc2(hidden)
        return out
    fc2 = self.fc2
    out = torch.empty((hidden.shape[0], fc2.output_size), dtype=hidden.dtype, device=hidden.device)
    weight_t = fc2.weight.t()
    group = get_tp_group().device_group
    torch.mm(hidden[:first], weight_t, out=out[:first])
    work = dist.all_reduce(out[:first], group=group, async_op=True)
    torch.mm(hidden[first:], weight_t, out=out[first:])
    work.wait()
    dist.all_reduce(out[first:], group=group)
    if record is not None:
        record(hidden.shape[0], first)
    return out


def _probe(fc2, device, plan, probe_rows=None):
    """与 rank 无关的输入上, 直接写入输出缓冲的 GEMM 是否与引擎路径逐位一致(不涉及集合通信)。

    三组形状: M = SPLIT + MIN_SECOND(恰好允许分块的最小 M)与 M = 16528(4K 请求)按 split_rows 分成两块分别写入;
    M = 256 整块写入。引擎路径是 fc2.quant_method.apply(fc2, x, bias), 与 RowParallelLinear.forward 传给它的参数相同。"""
    split, min_second = plan
    weight_t = fc2.weight.t()
    bias = None if (fc2.tp_rank > 0 or fc2.skip_bias_add) else fc2.bias
    generator = torch.Generator(device="cpu").manual_seed(1099)
    ok = True
    for rows in ((split + min_second, 2 * _ALIGN, _PROBE_ROWS) if probe_rows is None else probe_rows):
        first = split_rows(rows, split, min_second)
        x = torch.randn(rows, fc2.weight.shape[1], generator=generator).to(fc2.weight.dtype).to(device)
        engine = fc2.quant_method.apply(fc2, x, bias)
        direct = torch.empty((rows, fc2.output_size), dtype=engine.dtype, device=device)
        if first:
            torch.mm(x[:first], weight_t, out=direct[:first])
            torch.mm(x[first:], weight_t, out=direct[first:])
        else:
            torch.mm(x, weight_t, out=direct)
        same = torch.equal(engine, direct)
        print(f"H3_TP_OVERLAP PROBE rows={rows} first={first} bitwise_same={same}", flush=True)
        ok = ok and same
    torch.npu.synchronize()
    return ok


def _vote(ok, device):
    """两个 rank 对"本 rank 直接写入 GEMM 是否与引擎逐位一致"求和; 0 表示两边都一致。

    投票走默认进程组(world = TP = 2 时与 device_group 相同)。若某个 rank 在投票前退出, 对端由 HCCL 超时
    (或服务对工作进程退出的检测)结束, 不会无限等待。"""
    vote = torch.tensor([0 if ok else 1], dtype=torch.int64, device=device)
    dist.all_reduce(vote)
    return int(vote.item()) == 0


def _reason(fc2, world_size):
    """两个 rank 上必然相同的安装条件; 返回 None 表示可以安装。"""
    if world_size < 2:
        return "tp=1 (原路径没有 AllReduce; H3_DIT_PP2=1 下 fc2 的 tp_size 也是 1)"
    if world_size != 2:
        return f"requires tp=2, got {world_size}"
    if os.environ.get("H3_DIT_NPUGRAPH", "0") == "1":
        return "npugraph (H3_DIT_NPUGRAPH=1: 图捕获内不能有异步集合通信与流等待)"
    if dist is None or not (dist.is_available() and dist.is_initialized()):
        return "dist_not_initialized"
    if fc2 is None or not getattr(fc2, "reduce_results", False) or not getattr(fc2, "input_is_parallel", False):
        return "fc2_contract (需要 reduce_results=True 且 input_is_parallel=True 的 fc2)"
    if getattr(fc2, "bias", None) is not None:
        return "fc2_bias (带 bias 的 fc2 不在分块路径的契约内)"
    if fc2.output_size != fc2.weight.shape[0] or fc2.weight.shape[1] != fc2.input_size_per_partition:
        return f"fc2_shape (weight {tuple(fc2.weight.shape)} 与 output_size/input_size_per_partition 不符)"
    return None


def install(rank, pipeline):
    """给 MiniMaxH3MLP.forward 换成分块重叠实现; 返回是否已安装(两个 rank 的结论相同)。"""
    import vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks as blocks

    forward = blocks.MiniMaxH3MLP.forward
    if getattr(forward, "_h3_tp_overlap", False):
        install_out_overlap(rank, pipeline)
        return True
    blocks_list = getattr(getattr(pipeline, "transformer", None), "blocks", None)
    mlp = getattr(blocks_list[0], "mlp", None) if blocks_list else None
    fc2 = getattr(mlp, "fc2", None)
    reason = _reason(fc2, getattr(fc2, "tp_size", 1))
    if reason is not None:
        print(f"H3_TP_OVERLAP rank={rank} DISABLED {reason}", flush=True)
        return False
    device = fc2.weight.device
    try:
        plan = (_split(), _min_second())
        if sum(plan) > 32768:
            raise ValueError("FC2 split probe exceeds the row budget")
        ok = _probe(fc2, device, plan)
    except Exception as error:  # 探针出错按"不一致"处理: 两个 rank 仍然都到达投票
        print(f"H3_TP_OVERLAP rank={rank} PROBE_ERROR {type(error).__name__}: {error}", flush=True)
        ok = False
    if not _vote(ok, device):
        print(f"H3_TP_OVERLAP rank={rank} DISABLED probe (直接写入 GEMM 与引擎不逐位一致, 本 rank 一致={ok})",
              flush=True)
        return False

    split_calls = 0

    def record(rows, first):
        nonlocal split_calls
        split_calls += 1
        if split_calls == 1 or split_calls % 50 == 0:
            print(f"H3_TP_OVERLAP rank={rank} DISPATCHED calls={split_calls} rows={rows} "
                  f"first={first} second={rows-first}", flush=True)

    def wrapper(self, x):
        return _overlap_forward(self, x, plan, record)

    wrapper._h3_tp_overlap = True
    blocks.MiniMaxH3MLP.forward = wrapper
    print(f"H3_TP_OVERLAP rank={rank} ENABLED split={plan[0]} probe_bitwise_same={ok} min_second={plan[1]}", flush=True)
    pipeline._h3_fc2_overlap_verified = True
    pipeline._h3_fc2_overlap_plan = plan
    install_out_overlap(rank, pipeline)
    return True


# CPU/offline candidate: deliberately disabled unless explicitly selected.
# All 17 supported M values are probed at load time, rather than extrapolating
# the FC2 kernel-selection result to out_proj's different K=3584.
_OUT_ROWS = tuple(range(16384, 16641, 16))


def _out_forward(layer, x, original, plan, record=None):
    # TP attention supplies the same 2-D M,K shape on both ranks. This branch
    # depends only on M and the installation plan, never rank-local values.
    if x.dim() != 2 or x.shape[0] not in _OUT_ROWS:
        return original(x)
    first = split_rows(x.shape[0], *plan)
    if not first:
        return original(x)
    out = torch.empty((x.shape[0], layer.output_size), dtype=x.dtype, device=x.device)
    weight_t = layer.weight.t()
    group = get_tp_group().device_group
    torch.mm(x[:first], weight_t, out=out[:first])
    work = dist.all_reduce(out[:first], group=group, async_op=True)
    torch.mm(x[first:], weight_t, out=out[first:])
    work.wait()
    dist.all_reduce(out[first:], group=group)
    if record is not None:
        record(x.shape[0], first)
    return out, None


def _out_contract(layer, rank, device, linear_type, quant_type):
    return (type(layer) is linear_type and type(layer.quant_method) is quant_type
            and layer.tp_size == 2 and layer.tp_rank == rank
            and layer.reduce_results and layer.input_is_parallel
            and not layer.skip_bias_add and layer.bias is None
            and layer.output_size == 5376 and layer.input_size_per_partition == 3584
            and tuple(layer.weight.shape) == (5376, 3584)
            and layer.weight.dtype is torch.bfloat16 and layer.weight.device == device
            and layer.weight.is_contiguous()
            and "forward" not in layer.__dict__)


def install_out_overlap(rank, pipeline):
    """Install on this pipeline's 50 verified instances after a single global vote.

    Runtime shape changes outside the exhaustively probed M interval use the
    engine. As with FC2, an exception after collective dispatch must propagate;
    retrying the engine could issue mismatched collectives on the peer rank.
    This candidate relies on the existing TP attention same-shape/dtype contract.
    It does not promise recovery from rank-local tensor corruption or mutation.
    """
    if os.environ.get("H3_OUT_OVERLAP", "0") != "1":
        return False
    if getattr(pipeline, "_h3_out_overlap_installed", False):
        return True
    if not getattr(pipeline, "_h3_fc2_overlap_verified", False):
        print(f"H3_OUT_OVERLAP rank={rank} DISABLED fc2_not_verified", flush=True)
        return False
    block_list = pipeline.transformer.blocks
    # FC2 verification supplies a known device even if out_proj is malformed.
    device = block_list[0].mlp.fc2.weight.device
    layers, reason, ok = [], "", False
    try:
        from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod
        import vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks as blocks
        plan = pipeline._h3_fc2_overlap_plan
        if os.environ.get("H3_DIT_NPUGRAPH", "0") == "1":
            raise ValueError("npugraph")
        if len(block_list) != 50:
            raise ValueError("requires_50_blocks")
        for block in block_list:
            attention = block.attn
            layer = attention.out_proj
            if type(attention) is not blocks.MiniMaxH3Attention:
                raise ValueError("attention_type")
            if not _out_contract(layer, rank, device, RowParallelLinear, UnquantizedLinearMethod):
                raise ValueError("out_proj_contract")
            layers.append(layer)
        if len({id(layer) for layer in layers}) != 50:
            raise ValueError("aliased_out_proj")
        if not all(split_rows(rows, *plan) for rows in _OUT_ROWS):
            raise ValueError("plan_does_not_split_supported_rows")
        # Bounded to 17 M values, one layer, one input/output pair at a time.
        # This tests shape-dependent GEMM dispatch; the other layers retain
        # exactly the same native BF16 linear implementation and shape.
        ok = _probe(layers[0], device, plan, probe_rows=_OUT_ROWS)
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
    if not _vote(ok, device):
        print(f"H3_OUT_OVERLAP rank={rank} DISABLED local_ok={ok} reason={reason}", flush=True)
        return False
    calls = [0]

    def record(rows, first):
        calls[0] += 1
        if calls[0] == 1 or calls[0] % 50 == 0:
            print(f"H3_OUT_OVERLAP rank={rank} DISPATCHED calls={calls[0]} rows={rows} "
                  f"first={first} second={rows-first}", flush=True)

    # Mutate only after both ranks accept every instance and the probe.
    for layer in layers:
        original = layer.forward

        def forward(self, x, _original=original):
            return _out_forward(self, x, _original, plan, record)

        layer.forward = types.MethodType(forward, layer)
    pipeline._h3_out_overlap_installed = True
    print(f"H3_OUT_OVERLAP rank={rank} ENABLED layers=50 tested_m=16384:16640:16 "
          f"split={plan[0]} min_second={plan[1]}", flush=True)
    return True
