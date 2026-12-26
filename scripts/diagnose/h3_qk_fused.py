"""H3_QK_FUSED=1: one Triton kernel per tensor for the DiT q/k RMSNorm + RoPE chain.

The engine chain (vllm_omni.diffusion.layers.fused_qk_norm_rope._npu_qk_norm_rope) runs,
per tensor and per DiT block, npu_rms_norm, two repeat copies of the cos/sin table,
npu_rotary_mul and a concat: five kernels over the [T, 28, 128] activation. This module
replaces the five with one kernel that reproduces the chain bit for bit:
- the variance is the FP32 sum over the whole 128-wide row divided by 128 (the
  npu_rms_norm reduction; summing the 48/48/32 segments separately differs),
- the normalized value is rounded to bf16 after (x * rstd) * weight,
- npu_rotary_mul rounds cos/sin to bf16 before its FP32 products (the service passes a
  bf16 table, which is the same rounding).

The kernel reads q/k through their real token/head strides (they are slices of the qkv
projection row), so nothing is copied on input; it returns new contiguous bf16
[T, heads, 128] tensors holding the values the engine chain returns. Shapes outside the
contract (bf16 [T, heads, 128] with unit head stride, bf16 [128] weights, a float32 or
bf16 [T, 96] table on the activation device) use the engine function. A load-time probe
compares the kernel with the engine chain on the loaded device ("H3_QK_FUSED rank=<n>
DISABLED ..." when it differs); a failing call restores the engine function ("H3_QK_FUSED
FALLBACK ...").

_ROWS is 128: a 64-row tile is about 56% slower for this kernel, and tiles that also write
a zero-padded layout do not fit the NPU's 192 KB unified buffer at 128 rows.

H3_QK_FUSED_DEBUG=1 additionally compares the first call of each shape with the engine
function and runs the engine chain next to the kernel on every call, reporting both
device times from stream events ("H3_QK_FUSED TIMES ..."); it is for probes only.
"""
import os
import time

import torch
import triton
import triton.language as tl

_HEAD_DIM = 128
_ROTARY = 96
_ROWS = 128
_DECLINE = [""]  # reason of the last declined call (diagnostics only)


@triton.jit
def _qk_norm_rope_kernel(x_ptr, w_ptr, t_ptr, o_ptr, T, eps, row_stride, head_stride,
                         ROWS: tl.constexpr, H: tl.constexpr):
    """bf16 [T, H, 128] (any token/head strides) -> RMSNorm + RoPE values, contiguous bf16 [T, H, 128]."""
    head = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)[:, None]
    valid = rows < T
    src = rows * row_stride + head * head_stride
    da = tl.arange(0, 48)[None, :]
    dp = tl.arange(0, 32)[None, :]
    xa = tl.load(x_ptr + src + da, mask=valid, other=0.0).to(tl.float32)
    xb = tl.load(x_ptr + src + 48 + da, mask=valid, other=0.0).to(tl.float32)
    xp = tl.load(x_ptr + src + 96 + dp, mask=valid, other=0.0).to(tl.float32)
    xf = tl.load(x_ptr + src + tl.arange(0, 128)[None, :], mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xf * xf, axis=1) / 128.0 + eps)[:, None]
    ya = ((xa * rstd) * tl.load(w_ptr + da).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    yb = ((xb * rstd) * tl.load(w_ptr + 48 + da).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    yp = ((xp * rstd) * tl.load(w_ptr + 96 + dp).to(tl.float32)).to(tl.bfloat16)
    cos = tl.load(t_ptr + rows * 96 + da, mask=valid, other=0.0).to(tl.bfloat16).to(tl.float32)
    sin = tl.load(t_ptr + rows * 96 + 48 + da, mask=valid, other=0.0).to(tl.bfloat16).to(tl.float32)
    out = (rows * H + head) * 128
    tl.store(o_ptr + out + da, (ya * cos - yb * sin).to(tl.bfloat16), mask=valid)
    tl.store(o_ptr + out + 48 + da, (yb * cos + ya * sin).to(tl.bfloat16), mask=valid)
    tl.store(o_ptr + out + 96 + dp, yp, mask=valid)


def _decline(reason):
    _DECLINE[0] = reason
    return None


def _supported(x, weight, tokens, device):
    return (x.dim() == 3 and x.shape[0] == tokens and x.shape[1] > 0 and x.shape[2] == _HEAD_DIM
            and x.dtype is torch.bfloat16 and x.device == device and x.stride(2) == 1
            and x.stride(0) * max(tokens - 1, 0) + x.stride(1) * (x.shape[1] - 1) < 2**31  # int32 offsets
            and weight.shape == (_HEAD_DIM,) and weight.dtype is torch.bfloat16
            and weight.device == device and weight.stride(0) == 1)


def _fused(q, k, q_weight, k_weight, rope_table, eps):
    """Returns (q, k) with the engine chain's values, or None (reason in _DECLINE[0])."""
    tokens, device = q.shape[0], q.device
    # float32 table (rounded to bf16 inside the kernel) and the bf16 table the service passes.
    if not (q.dim() == 3 and k.dim() == 3 and _supported(q, q_weight, tokens, device)
            and _supported(k, k_weight, tokens, device)
            and rope_table.shape == (tokens, _ROTARY) and rope_table.device == device
            and rope_table.dtype in (torch.float32, torch.bfloat16) and rope_table.is_contiguous()):
        return _decline("contract")
    outputs = []
    for x, weight in ((q, q_weight), (k, k_weight)):
        out = torch.empty((tokens, x.shape[1], _HEAD_DIM), dtype=torch.bfloat16, device=device)
        _qk_norm_rope_kernel[(triton.cdiv(tokens, _ROWS), x.shape[1])](
            x, weight, rope_table, out, tokens, eps, x.stride(0), x.stride(1), ROWS=_ROWS, H=x.shape[1])
        outputs.append(out)
    return tuple(outputs)


def _ms(fn, iters=3):
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - start) * 1000)
    return round(best, 3)


def _probe(original, device):
    """Load-time check on the loaded device: compiles the kernel; it must match the engine chain."""
    tokens, heads = 512, 28
    generator = torch.Generator().manual_seed(7)
    qkv = (torch.randn(tokens, 3 * heads * _HEAD_DIM, generator=generator) * 2.0).to(device).bfloat16()
    q = qkv[:, : heads * _HEAD_DIM].view(tokens, heads, _HEAD_DIM)
    k = qkv[:, heads * _HEAD_DIM: 2 * heads * _HEAD_DIM].view(tokens, heads, _HEAD_DIM)
    q_weight = (1.0 + 0.1 * torch.randn(_HEAD_DIM, generator=generator)).to(device).bfloat16()
    k_weight = (1.0 + 0.1 * torch.randn(_HEAD_DIM, generator=generator)).to(device).bfloat16()
    for table in (torch.randn(tokens, _ROTARY, generator=generator).to(device),
                  torch.randn(tokens, _ROTARY, generator=generator).bfloat16().to(device)):
        reference = original(q, k, q_weight, k_weight, table, 1e-5)
        candidate = _fused(q, k, q_weight, k_weight, table, 1e-5)
        torch.npu.synchronize(device)
        if candidate is None or not all(torch.equal(a, b) for a, b in zip(candidate, reference)):
            raise RuntimeError(f"probe mismatch table={table.dtype} reason={_DECLINE[0]}")
    return _ms(lambda: _fused(q, k, q_weight, k_weight, table, 1e-5))


def _wrapper(original, debug):
    """The replacement for fused_qk_norm_rope."""
    state = {"fast": 0, "orig": 0, "shapes": set(), "errors": 0}
    events = []  # debug only: (fused start, fused end, engine end) event triples of calls not yet reported

    def fused(q, k, q_weight, k_weight, rope_table, eps, *args, **kwargs):
        out = None
        marks = [torch.npu.Event(enable_timing=True) for _ in range(3)] if debug else None
        if marks:
            marks[0].record()
        if not args and not kwargs:  # the H3 call passes positional arguments only
            try:
                out = _fused(q, k, q_weight, k_weight, rope_table, eps)
            except Exception as error:  # optional speedup: this call uses the engine chain, the fast path stays installed
                state["errors"] += 1
                if state["errors"] <= 5 or state["errors"] % 100 == 0:
                    print(f"H3_QK_FUSED FALLBACK call={state['errors']} {type(error).__name__}: {error}", flush=True)
        state["fast" if out is not None else "orig"] += 1
        if marks:
            marks[1].record()
            if out is not None:  # paired reference on the same inputs, its result is unused
                original(q, k, q_weight, k_weight, rope_table, eps)
                marks[2].record()
                events.append(marks)
            shape = (tuple(q.shape), q.stride(), rope_table.dtype)
            if shape not in state["shapes"]:
                state["shapes"].add(shape)
                reference = original(q, k, q_weight, k_weight, rope_table, eps)
                equality = "n/a" if out is None else " ".join(
                    f"equal={bool(torch.equal(a, b))}" for a, b in zip(out, reference))
                print(f"H3_QK_FUSED SHAPE q={tuple(q.shape)} k={tuple(k.shape)} stride={q.stride()} "
                      f"table={rope_table.dtype} fast={out is not None} reason={_DECLINE[0]} {equality}",
                      flush=True)
        return original(q, k, q_weight, k_weight, rope_table, eps, *args, **kwargs) if out is None else out

    fused._h3_qk_fused = True
    return fused


def install(rank, device):
    """Patches fused_qk_norm_rope as seen by minimax_h3_blocks (the DiT attention)."""
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks

    original = blocks.fused_qk_norm_rope
    if getattr(original, "_h3_qk_fused", False):
        return
    debug = os.environ.get("H3_QK_FUSED_DEBUG", "0") == "1"
    probe_ms = _probe(original, device)
    blocks.fused_qk_norm_rope = _wrapper(original, debug)
    print(f"H3_QK_FUSED rank={rank} INSTALLED rows={_ROWS} device={device} probe_ms={probe_ms} "
          f"debug={debug}", flush=True)
    return True
