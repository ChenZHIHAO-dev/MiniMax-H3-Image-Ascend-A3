"""H3_ATTN_FUSED_PREPOST=1: fold the laser-attention pre/post processing into Triton kernels.

The shipped path (vllm_omni flash_attn._forward_prefix_kv_slice_npu + mindiesd
attention_forward) runs, per attention call, three elementwise divisions by the
power-of-two ``laser_input_scale``, zero-padding copies up to a multiple of 256,
``transpose(1, 2).contiguous()`` copies, a ``value.to(float16)`` copy and a final
``out * scale``: several passes over ~119 MB. This module replaces them with one
pass over q, k, v each (BSND -> BNSD, scaled, zero-padded, v in fp16) and one pass
over the output (BNSD -> BSND, scaled back), then calls ``laser_attention`` with the
arguments mindiesd passes.

What the service actually calls: the packed documents are padded to the sequence
alignment, so the valid lengths are usually not multiples of 256 (16640 rows,
16504 valid). mindiesd's runtime selector only picks the laser kernel when
q_seqlen == kv_seqlen and both are multiples of 256 / >= 2048, so for these
shapes the shipped path ends in ``FlashAttentionScore.forward_attn_bnsd``. The
fast path slices q/k/v to the valid lengths, zero-pads them to a multiple of 256
and runs the laser kernel itself: for the valid rows this is a kernel
replacement, not a refactor of the shipped call. In the service the outputs on the
valid rows are bitwise equal to the shipped path (H3_ATTN_FUSED_PREPOST_DEBUG=1);
the request PNGs are byte-identical to the control run.

Numerical contract: the scale factor must be an integer power of two, so the scaling
is exact in bf16/fp16 and the only rounding is the fp16 conversion of v, as in the
shipped laser path (bf16 -> fp32 -> fp16). The laser kernel gets the same scale value
(softmax_scale * factor**2), the same zero padding and ``pre_tokens`` the shipped
laser path would pass. Padded query rows (a [real, pad] packing) are returned as
zeros; the engine never consumes them.

q, k, v may be non-contiguous views: in the service they are slices of one qkv
projection row (minimax_h3_blocks._project_qkv), so the kernels read them through
their real token and head strides and hand the laser kernel contiguous tensors,
which it requires.

Supported contract (what the shipped prefix-slice path handles): head_dim 128,
batch 1, bf16 inputs, unit stride on the head dimension, same head count for q/k/v,
and a laser-supported valid shape. Anything else falls back to the shipped path.
Nothing is cached across calls besides compiled kernels; the fp16 copies are local
to the call.

H3_ATTN_FUSED_PREPOST_DEBUG=1 additionally compares each new shape once against the
shipped method (valid rows) and logs per-call timings; it is for probes only.
"""
import os
import time

import torch
import triton
import triton.language as tl

_MAX_TOKEN = 2**31 - 1
_HEAD_DIM = 128
_ROWS = 64
_PAD = 256
_OUTPUT_META = set()
_DECLINE = [""]  # reason of the last declined fast path (diagnostics only)


# S / S_PAD are runtime arguments (not tl.constexpr): a constexpr sequence length compiles a new
# binary for every prompt length, which costs seconds per new prompt on a cold Triton cache.
# do_not_specialize keeps one binary per dtype instead of splitting on S % 16 == 0.
@triton.jit(do_not_specialize=["S", "S_PAD"])
def _to_bnsd_kernel(src, dst, factor, stride_s, stride_h, S, S_PAD,
                    ROWS: tl.constexpr, OUT_FP16: tl.constexpr):
    """[S, N, D] with the given token/head strides -> contiguous [S_PAD, N, D] (zero padded), times factor."""
    head = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, 128)[None, :]
    value = tl.load(src + rows * stride_s + head * stride_h + cols, mask=rows < S, other=0.0).to(tl.float32) * factor
    offset = head * (S_PAD * 128) + rows * 128 + cols
    if OUT_FP16:
        tl.store(dst + offset, value.to(tl.float16))
    else:
        tl.store(dst + offset, value.to(tl.bfloat16))


@triton.jit(do_not_specialize=["S"])
def _to_bsnd_kernel(src, dst, factor, stride_n, stride_s, S, C: tl.constexpr,
                    ROWS: tl.constexpr):
    """[N, S_PAD, D] contiguous -> contiguous [S, N, D] (first S rows), times factor."""
    head = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)[:, None]
    cols = tl.arange(0, 128)[None, :]
    valid = rows < S
    value = tl.load(src + head * stride_n + rows * stride_s + cols, mask=valid).to(tl.float32) * factor
    offset = rows * C + head * 128 + cols
    tl.store(dst + offset, value.to(tl.bfloat16), mask=valid)


def _pad256(seq):
    return -(-seq // _PAD) * _PAD


def _to_bnsd(x, factor, out_dtype):
    """[1, S, N, 128] (any token/head strides) -> [1, N, ceil(S/256)*256, 128] contiguous."""
    if x.ndim != 4 or x.shape[0] != 1 or x.shape[-1] != _HEAD_DIM or x.stride(-1) != 1:
        raise ValueError("expected [1, S, H, 128] with unit inner stride")
    seq, heads = x.shape[1], x.shape[2]
    seq_pad = _pad256(seq)
    if seq <= 0 or heads <= 0 or seq_pad * heads * _HEAD_DIM >= 2**31:
        raise ValueError("invalid BNSD size for int32 offsets")
    if (seq_pad - 1) * x.stride(1) + (heads - 1) * x.stride(2) + _HEAD_DIM > 2**31:
        raise ValueError("source offset exceeds int32")
    out = torch.empty((1, heads, seq_pad, _HEAD_DIM), dtype=out_dtype, device=x.device)
    _to_bnsd_kernel[(seq_pad // _ROWS, heads)](x, out, factor, x.stride(1), x.stride(2), S=seq, S_PAD=seq_pad,
                                               ROWS=_ROWS, OUT_FP16=out_dtype is torch.float16)
    return out


def _to_bsnd(x, seq, factor, dst=None):
    """[1, N, S_PAD, 128] contiguous -> first `seq` rows of the contiguous bf16 [1, >=seq, N, 128] dst."""
    heads = x.shape[1]
    if dst is None:
        dst = torch.empty((1, seq, heads, _HEAD_DIM), dtype=torch.bfloat16, device=x.device)
    _to_bsnd_kernel[(-(-seq // _ROWS), heads)](x, dst, factor, x.stride(1), x.stride(2), S=seq,
                                               C=heads * _HEAD_DIM, ROWS=_ROWS)
    return dst


def _warmup(device, heads=28):
    """Compiles the three kernels once at load time on a small qkv row with the service layout
    and strides. S and S_PAD are runtime arguments, so these binaries serve every sequence length;
    without this the first request of each rank would pay the compile on a cold cache."""
    qkv = torch.zeros((1, 256, 3 * heads * _HEAD_DIM), dtype=torch.bfloat16, device=device)
    q, k, v = (part.view(1, 256, heads, _HEAD_DIM) for part in qkv.split(heads * _HEAD_DIM, dim=-1))
    _to_bnsd(q, 1.0 / 256, torch.bfloat16)
    _to_bnsd(k, 1.0 / 256, torch.bfloat16)
    out = _to_bnsd(v, 1.0 / 256, torch.float16)
    # laser_attention returns fp16 and the fast path converts it back to bf16 before _to_bsnd,
    # so the warmup must hand _to_bsnd a bf16 input to compile the binary the service uses.
    _to_bsnd(out.to(torch.bfloat16), 256, 256.0)
    torch.npu.synchronize()


def _decline(reason):
    _DECLINE[0] = reason
    return None


def _laser_supports(heads, seq_q, seq_k, dtype):
    """mindiesd's own shape rule for the laser kernel (AscendLaserAttention.is_supported_shape)."""
    from mindiesd.layers.flash_attn.ascend_laser_attention import AscendLaserAttention
    from mindiesd.layers.flash_attn.attention_operate import AttentionParam

    return bool(AscendLaserAttention.is_supported_shape(
        AttentionParam(1, heads, _HEAD_DIM, seq_q, seq_k, dtype, head_first=False)))


def _shipped_op_name(query, key, value, scale):
    """Op mindiesd's runtime selection picks for the tensors the shipped path passes (diagnostics)."""
    from mindiesd.layers.flash_attn.attention_func import get_attention_function_runtime
    from mindiesd.layers.flash_attn.attention_operate import AttentionParam

    param = AttentionParam(query.shape[0], query.shape[-2], query.shape[-1], query.shape[1], key.shape[1],
                           query.dtype, False)
    func = getattr(get_attention_function_runtime(param, query, key, value, None, scale), "func", None)
    owner = getattr(func, "__self__", None)
    return f"{getattr(owner, '__name__', type(owner).__name__)}.{getattr(func, '__name__', '')}"


def _fast_path(backend, query, key, value, extra, softmax_scale):
    """Returns the BSND output, or None (reason in _DECLINE[0]) when the fast path does not apply."""
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return _decline("dim")
    if query.shape[0] != 1 or key.shape[0] != 1 or value.shape[0] != 1:
        return _decline("batch")
    heads = query.shape[2]
    if key.shape[2] != heads or value.shape[2] != heads or key.shape[1] != value.shape[1]:
        return _decline("heads")
    if any(t.shape[-1] != _HEAD_DIM for t in (query, key, value)):
        return _decline("head_dim")
    if any(t.dtype is not torch.bfloat16 for t in (query, key, value)):
        return _decline("dtype")
    if any(t.stride(-1) != 1 for t in (query, key, value)):
        return _decline("stride")
    scale_raw = extra.get("laser_input_scale")
    factor = float(scale_raw) if isinstance(scale_raw, (int, float)) and scale_raw > 1 else 1.0
    whole = int(factor)
    if factor != whole or whole & (whole - 1):
        return _decline("scale")  # only exact power-of-two scaling keeps the shipped numerics
    resolved = backend._resolve_packed_seq_npu(query, key, extra)
    if resolved is None:
        return _decline("packed_contract")  # not the prefix-slice contract the shipped path handles
    used_q, used_k = resolved[0][0], resolved[1][0]
    total_q = query.shape[1]
    query, key, value = query[:, :used_q], key[:, :used_k], value[:, :used_k]
    if max(_pad256(used_q), _pad256(used_k)) * heads * _HEAD_DIM >= 2**31:
        return _decline("int32_out")
    if max(t.stride(1) * (t.shape[1] - 1) + t.stride(2) * (t.shape[2] - 1) for t in (query, key, value)) >= 2**31:
        return _decline("int32_in")  # keep the in-kernel int32 offsets safe
    if not _laser_supports(heads, used_q, used_k, query.dtype):
        return _decline("laser_shape")  # mindiesd would not run the laser kernel for this shape

    from mindiesd.layers import _custom_ops as ops

    inverse = 1.0 / factor
    q_b = _to_bnsd(query, inverse, torch.bfloat16)
    k_b = _to_bnsd(key, inverse, torch.bfloat16)
    v_b = _to_bnsd(value, inverse, torch.float16)
    k_pad = _pad256(used_k)
    pre_tokens = _MAX_TOKEN if used_k % _PAD == 0 else k_pad - used_k  # as AscendLaserAttention.forward_attn_bnsd
    _, out = ops.laser_attention(q_b, k_b, v_b, None, None, None, softmax_scale * factor * factor, heads,
                                 "BNSD", 1.0, pre_tokens, 1, True)
    # One record per padded layout, without reading any device value.
    layout = (out.dtype, query.dtype, heads, k_pad)
    if len(_OUTPUT_META) < 8 and layout not in _OUTPUT_META:
        _OUTPUT_META.add(layout)
        print(f"H3_LASER_LAYOUT device={out.device} raw={out.dtype} target={query.dtype} "
              f"heads={heads} padded={k_pad} stride={out.stride()}", flush=True)
    if out.dtype is not query.dtype:  # same round trip as AscendLaserAttention.la_postprocess_output
        out = out.to(torch.float16).to(query.dtype)
    if used_q == total_q:
        return _to_bsnd(out, used_q, factor)
    padded = torch.empty((1, total_q, heads, _HEAD_DIM), dtype=torch.bfloat16, device=out.device)
    padded[:, used_q:] = 0  # padding rows: never consumed downstream
    return _to_bsnd(out, used_q, factor, padded)


def _ms(fn, iters=3):
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - start) * 1000)
    return round(best, 3)


def install():
    """Patches FlashAttentionImpl._forward_prefix_kv_slice_npu (class attribute)."""
    from vllm_omni.diffusion.attention.backends import flash_attn as backend_module

    cls = backend_module.FlashAttentionImpl
    original = getattr(cls, "_forward_prefix_kv_slice_npu", None)  # AttributeError: the engine changed
    if original is None or getattr(original, "_h3_fused_prepost", False):
        raise AttributeError("FlashAttentionImpl._forward_prefix_kv_slice_npu not found or already patched")
    debug = os.environ.get("H3_ATTN_FUSED_PREPOST_DEBUG", "0") == "1"
    state = {"fast": 0, "orig": 0, "shapes": set(), "errors": 0}

    def fused(self, query, key, value, extra):
        try:
            out = _fast_path(self, query, key, value, extra, self.softmax_scale)
        except Exception as error:  # optional speedup: this call uses the shipped path, the fast path stays installed
            state["errors"] += 1
            if state["errors"] <= 5 or state["errors"] % 100 == 0:
                print(f"H3_ATTN_FUSED_PREPOST FALLBACK call={state['errors']} {type(error).__name__}: {error}", flush=True)
            return original(self, query, key, value, extra)
        fast = out is not None
        state["fast" if fast else "orig"] += 1
        if debug:
            resolved = self._resolve_packed_seq_npu(query, key, extra)
            fast_now = fast  # reason below is only valid for a declined call
            shape = (tuple(query.shape), tuple(key.shape), None if resolved is None else (resolved[0][0], resolved[1][0]),
                     "" if fast_now else _DECLINE[0])
            if shape not in state["shapes"]:
                state["shapes"].add(shape)
                used_q, used_k = (0, 0) if resolved is None else (resolved[0][0], resolved[1][0])
                scale = self.softmax_scale * float(extra.get("laser_input_scale", 1.0)) ** 2
                reference = original(self, query, key, value, extra)
                candidate = _fast_path(self, query, key, value, extra, self.softmax_scale)
                if candidate is None:
                    equality = "n/a"
                else:
                    diff = (candidate[:, :used_q].float() - reference[:, :used_q].float()).abs()
                    equality = f"equal={bool(torch.equal(candidate[:, :used_q], reference[:, :used_q]))} " \
                               f"maxdiff={float(diff.max()):.6g} refmax={float(reference[:, :used_q].float().abs().max()):.3f}"
                print(
                    f"H3_ATTN_FUSED_PREPOST SHAPE q={query.shape[1]} k={key.shape[1]} used_q={used_q} used_k={used_k} "
                    f"fast={candidate is not None} reason={_DECLINE[0]} shipped_op="
                    f"{_shipped_op_name(query / 256.0, key[:, :used_k] / 256.0, value[:, :used_k] / 256.0, scale)} {equality} "
                    f"orig_ms={_ms(lambda: original(self, query, key, value, extra))} "
                    f"fast_ms={_ms(lambda: _fast_path(self, query, key, value, extra, self.softmax_scale)) if candidate is not None else -1.0}",
                    flush=True,
                )
            if (state["fast"] + state["orig"]) % 300 == 0:
                print(f"H3_ATTN_FUSED_PREPOST COUNTS fast={state['fast']} orig={state['orig']}", flush=True)
        return original(self, query, key, value, extra) if out is None else out

    fused._h3_fused_prepost = True
    cls._forward_prefix_kv_slice_npu = fused

    if debug:  # shows whether this class's forward runs at all
        original_forward = cls.forward
        forward_seen = [False]

        def forward(self, query, key, value, attn_metadata):
            if not forward_seen[0]:
                forward_seen[0] = True
                extra = attn_metadata.extra if attn_metadata is not None else {}
                print(
                    f"H3_ATTN_FUSED_PREPOST FORWARD impl={type(self).__name__} file={backend_module.__file__} "
                    f"fa_type={os.environ.get('MINDIE_SD_FA_TYPE')} extra_keys={sorted(extra)}",
                    flush=True,
                )
            return original_forward(self, query, key, value, attn_metadata)

        cls.forward = forward

    print(f"H3_ATTN_FUSED_PREPOST INSTALLED rows={_ROWS} debug={debug}", flush=True)
    if torch.npu.is_initialized():  # the worker: compile at load time, not in the first request
        try:
            start = time.perf_counter()
            _warmup(f"npu:{torch.npu.current_device()}")
            print(f"H3_ATTN_FUSED_PREPOST WARMUP compiled=3 ms={round((time.perf_counter() - start) * 1000)}", flush=True)
        except Exception as error:  # the kernels then compile lazily in the first request
            print(f"H3_ATTN_FUSED_PREPOST WARMUP SKIP {type(error).__name__}: {error}", flush=True)
    return True
