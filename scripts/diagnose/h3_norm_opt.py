"""H3_NORM_OPT=1: segmented memory access for the indexed-modulation RMSNorm kernel of the DiT blocks.

The engine kernel (``vllm_omni.diffusion.layers.indexed_modulation.rms_norm_indexed_scale_shift``) processes each
row in one 8192-wide masked block although the hidden size is 5376, so 34% of the vector lanes are masked off. The
kernel here keeps every FP32 operation of the engine kernel and only splits the per-element affine tail into unmasked
segments 4096 + 1024 + 256: the row variance is still the FP32 sum over the same masked 8192-wide block. The output
is the engine output bit for bit. A segmented variant of ``indexed_gate`` was tried as well; it was not faster
inside the service (results/exp-089-norm-kernels/summary.md), so it is not installed.

``eps`` stays a compile-time constant of the RMS kernel, as in the engine kernel; the load-time probe compiles the
kernel with the ``eps`` the service passes (``install(..., eps=...)``), so the first request does not compile. A probe
difference leaves the engine function in place ("H3_NORM_OPT ... DISABLED"). Shapes outside the contract (another
hidden size, non-unit inner strides, int32 offsets) and a failing call use the engine function ("H3_NORM_OPT
FALLBACK ..."). The kernel is specialized on the hidden size, ``eps`` and the block width only: the row count is the
grid size, so a longer prompt does not trigger a recompilation.

H3_NORM_OPT_DEBUG=1 compares the first call of every shape with the engine function, prints the wall
time of that first call and both device times over alternating repeats ("H3_NORM_OPT DEBUG ..."); a
first call that the fast path declines is printed as "... DECLINED <reason>".
"""

from __future__ import annotations

import functools
import os
import time

import torch
import triton
import triton.language as tl

HIDDEN = 5376
BLOCK = 8192  # 行内平方和仍用出厂内核的 8192 宽带掩码分块(逐位一致的前提)
EPS = 1e-6  # 未指定时装载期自检使用的 eps; 服务里传各块自己的 norm_eps
_RANK = 0


@triton.jit
def _rms_tail(o_ptr, x_ptr, w_ptr, sh_ptr, sc_ptr, x_base, o_base, col, rstd, C: tl.constexpr):
    d = tl.arange(0, C)
    x = tl.load(x_ptr + x_base + d).to(tl.float32)
    w = tl.load(w_ptr + col + d).to(tl.float32)
    sh = tl.load(sh_ptr + col + d).to(tl.float32)
    sc = tl.load(sc_ptr + col + d).to(tl.float32)
    tl.store(o_ptr + o_base + d, x * rstd * w * (1.0 + sc) + sh)


@triton.jit
def _rms_kernel(o_ptr, x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr, hidden_size: tl.constexpr, eps: tl.constexpr,
                stride_o_row, stride_x_row, stride_shift_row, stride_scale_row, stride_indices, row_offset,
                block_n: tl.constexpr):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(idx_ptr + row * stride_indices)
    xf = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(xf * xf, axis=0) / hidden_size
    rstd = tl.rsqrt(variance + eps)
    shift_row = sh_ptr + index * stride_shift_row
    scale_row = sc_ptr + index * stride_scale_row
    _rms_tail(o_ptr, x_ptr, w_ptr, shift_row, scale_row, row * stride_x_row, row * stride_o_row, 0, rstd, 4096)
    _rms_tail(o_ptr, x_ptr, w_ptr, shift_row, scale_row, row * stride_x_row + 4096, row * stride_o_row + 4096, 4096,
              rstd, 1024)
    _rms_tail(o_ptr, x_ptr, w_ptr, shift_row, scale_row, row * stride_x_row + 5120, row * stride_o_row + 5120, 5120,
              rstd, 256)


def _offsets_fit(rows: int, stride: int) -> bool:
    return rows * stride + HIDDEN < 2**31


def _contract(x, indices, *tables: torch.Tensor) -> tuple[int, str]:
    """返回 (行数, 不满足合同的原因); 行数为 0 时调用方交给引擎函数。"""
    if x.dim() != 2 or x.shape[1] != HIDDEN:
        return 0, f"shape={tuple(x.shape)}"
    if x.device.type != "npu" or x.dtype != torch.bfloat16:
        return 0, f"device={x.device.type} dtype={x.dtype}"
    if indices.dim() != 1 or indices.shape[0] != x.shape[0] or x.stride(1) != 1:
        return 0, "indices or inner stride"
    if not _offsets_fit(x.shape[0], x.stride(0)):
        return 0, "int32 offsets"
    for table in tables:
        if table.dim() != 2 or table.shape[1] != HIDDEN or table.stride(1) != 1 or table.dtype != torch.bfloat16:
            return 0, "modulation table"
    return x.shape[0], ""


def _fast_rms(x, weight, shift, scale, indices, eps) -> tuple[torch.Tensor | None, str]:
    rows, reason = _contract(x, indices, shift, scale)
    if not rows:
        return None, reason
    if weight.shape != (HIDDEN,) or weight.stride(0) != 1 or weight.dtype != torch.bfloat16:
        return None, "norm weight"
    output = torch.empty_like(x)
    # eps 与出厂内核一样是编译期常量: 运算顺序和舍入不变, 每个 eps 值只编译一次。
    _launch(_rms_kernel, rows, output, x, weight, shift, scale, indices, HIDDEN, eps, output.stride(0), x.stride(0),
            shift.stride(0), scale.stride(0), indices.stride(0), block_n=BLOCK, num_warps=4)
    return output, ""


def _launch(kernel, rows, *args, **kwargs):
    from vllm_omni.diffusion.layers import indexed_modulation

    indexed_modulation._launch_row_chunks(kernel, rows, "npu", *args, **kwargs)


def _pair_us(fast, engine, iters=8):
    """两种实现交替各排 iters 次后统一同步, 返回各自的最小设备耗时(微秒)。

    流上不留空隙, 主机侧的下发开销被前一个内核掩盖; 取最小值近似纯设备时间。
    """
    events = []
    for _ in range(iters):
        for call in (fast, engine):
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            call()
            end.record()
            events.append((start, end))
    torch.npu.synchronize()
    times = [start.elapsed_time(end) * 1e3 for start, end in events]
    return min(times[0::2]), min(times[1::2])


def _wrap(original, fast, label: str, debug: bool):
    seen = set()
    errors = {"count": 0}

    @functools.wraps(original)
    def replaced(*args, **kwargs):
        output, reason = None, ""
        key = None
        first = False
        first_ms = 0.0
        if not kwargs:
            if debug:
                key = tuple(tensor.shape for tensor in args if isinstance(tensor, torch.Tensor))
                first = (label, key) not in seen
                seen.add((label, key))
                started = time.perf_counter()
            try:
                output, reason = fast(*args)
            except Exception as error:  # 可选加速: 仅本次调用回到出厂内核, 快路径保持安装
                first = False
                errors["count"] += 1
                if errors["count"] <= 5 or errors["count"] % 100 == 0:
                    print(f"H3_NORM_OPT FALLBACK {label} call={errors['count']} {type(error).__name__}: {error}",
                          flush=True)
            if debug:
                first_ms = (time.perf_counter() - started) * 1e3
        if output is None:
            if first:
                print(f"H3_NORM_OPT DEBUG rank={_RANK} {label} shape={key} DECLINED {reason} "
                      f"first_ms={first_ms:.1f}", flush=True)
            return original(*args, **kwargs)
        if first:
            equal = torch.equal(output, original(*args))
            torch.npu.synchronize()
            segmented_us, engine_us = _pair_us(lambda: fast(*args), lambda: original(*args))
            print(
                f"H3_NORM_OPT DEBUG rank={_RANK} {label} shape={key} equal={equal} first_ms={first_ms:.1f} "
                f"segmented_us={segmented_us:.1f} engine_us={engine_us:.1f}",
                flush=True,
            )
        return output

    replaced._h3_norm_opt = True
    return replaced


def install(rank: int, device, eps: float = EPS) -> None:
    """用分段内核替换 minimax_h3_blocks 里的 rms_norm_indexed_scale_shift; 装载期自检不通过则抛错, 由调用方保持出厂内核。

    eps 是服务实际传给 RMS 内核的值(各 DiT 块的 norm_eps), 自检用它编译, 首个请求不再触发编译。
    """
    global _RANK
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks

    name = "rms_norm_indexed_scale_shift"
    original = getattr(blocks, name)
    if getattr(original, "_h3_norm_opt", False):
        return
    debug = os.environ.get("H3_NORM_OPT_DEBUG", "0") == "1"
    # 装载期自检: 在本 rank 的设备上编译内核, 并与引擎函数逐位比对。
    generator = torch.Generator().manual_seed(89)
    rows = 1024
    x = (torch.randn(rows, HIDDEN, generator=generator) * 0.5).to(device).bfloat16()
    weight = torch.randn(HIDDEN, generator=generator).to(device).bfloat16()
    table = [torch.randn(4, HIDDEN, generator=generator).to(device).bfloat16() for _ in range(2)]
    indices = torch.arange(rows, device=device) % 4
    torch.npu.synchronize()
    started = time.perf_counter()
    output, _ = _fast_rms(x, weight, table[0], table[1], indices, eps)
    if output is None or not torch.equal(output, original(x, weight, table[0], table[1], indices, eps)):
        raise RuntimeError(f"probe mismatch: {name}")
    torch.npu.synchronize()
    _RANK = rank
    blocks.rms_norm_indexed_scale_shift = _wrap(original, _fast_rms, name, debug)
    print(
        f"H3_NORM_OPT rank={rank} INSTALLED hidden={HIDDEN} segments=4096+1024+256 eps={eps} "
        f"probe_ms={(time.perf_counter() - started) * 1e3:.0f} debug={debug}",
        flush=True,
    )
