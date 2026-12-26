"""Release-time worker hooks: identity check, optional speedups and host-memory control.

H3_NORM_TILED=1 (default 0) swaps the three indexed-modulation Triton kernels the DiT
blocks call (RMSNorm with shift/scale, gated RMSNorm, indexed gate) for re-tiled
variants in scripts/diagnose/h3_norm_kernels.py: same arithmetic in FP32, but one
program covers several token rows and walks the hidden axis in chunks. A load-time
probe compares them with the shipped kernels; a failing probe keeps the shipped
kernels ("H3_NORM_TILED rank=<n> DISABLED ..."), a failing call restores them
("H3_NORM_TILED rank=<n> FALLBACK ...").

H3_ATTN_FUSED_PREPOST=1 (default 0) replaces the elementwise pre/post processing
around the attention kernel (divide by 256, two transpose copies, the fp16 copy of
v, the final multiply) by the Triton kernels in scripts/diagnose/h3_attn_layout.py.
For the padded packed shapes of the service the shipped path does not select the
laser kernel; the fast path slices q/k/v to the valid lengths, zero-pads them to a
multiple of 256 and runs the laser kernel (fp16 v inside the kernel call, as in the
shipped laser path). Valid-row outputs are bitwise equal to the shipped path. Shapes
outside the contract (batch 1, head_dim 128, bf16, laser-supported valid lengths) use
the shipped path. A failing installation logs "H3_ATTN_FUSED_PREPOST rank=<n>
DISABLED ..."; a failing call uses the shipped method for that call only; the fast path stays installed
("H3_ATTN_FUSED_PREPOST FALLBACK ...").

H3_QK_FUSED=1 (the default entry sets it to 1) replaces the five kernels the DiT q/k RMSNorm + RoPE chain
runs per tensor (npu_rms_norm, two cos/sin repeats, npu_rotary_mul, concat) by the
one Triton kernel in scripts/diagnose/h3_qk_fused.py, which reproduces the chain's
bf16 outputs bit for bit. A load-time probe compares both on the loaded device
("H3_QK_FUSED rank=<n> DISABLED ..." on a difference); shapes outside the contract and
a failing call uses the engine function for that call only ("H3_QK_FUSED FALLBACK ...").

H3_NORM_OPT=1 (default 0) replaces the indexed-modulation RMSNorm kernel the DiT blocks call
(rms_norm_indexed_scale_shift) by the segmented kernel in scripts/diagnose/h3_norm_opt.py, which
reproduces the engine output bit for bit. A load-time probe compares both on the loaded device
("H3_NORM_OPT rank=<n> DISABLED ..." on a difference); shapes outside the contract and a failing
call uses the engine function for that call only ("H3_NORM_OPT FALLBACK ...").
The RMS kernel takes eps as a compile-time constant like the engine kernel; the probe compiles it with
the eps of the DiT blocks, so the first request does not compile. When the switch is off this module
is not imported.

H3_TP_OVERLAP=1 (default 0) splits the MLP fc2 of every DiT block along the token dimension into two
blocks (first block at most H3_TP_OVERLAP_SPLIT rows, default 8192, multiple of 128) and overlaps the
AllReduce of the first block with the GEMM of the second one (scripts/diagnose/h3_tp_overlap.py). The
GEMM of each block is written straight into the preallocated [M, H] output, so nothing is concatenated.
The first AllReduce is issued asynchronously from the compute stream (torch_npu runs HCCL on its own
runtime stream) and joined with work.wait() after the second GEMM; both ranks derive the split from the
same inputs, so the two AllReduce calls are issued and executed in the same order on both ranks. A
load-time check on rank-independent data compares both the split write (M = SPLIT + MIN_SECOND (default tail 4096) and M = 16528,
the 4K request) and the whole write (M = 256) with the engine's quant_method.apply, and both ranks vote; on a
difference or a probe error both ranks keep the engine path ("H3_TP_OVERLAP rank=<n> DISABLED ..."). Small M (below
SPLIT + MIN_SECOND (default tail 4096)) and non-2D hidden states use the engine path. It is refused together with H3_DIT_NPUGRAPH=1 and
under H3_DIT_PP2=1 (fc2.tp_size is 1 there). H3_SYNC_AUDIT wraps torch.distributed.all_reduce directly, so it
counts both AllReduce calls of a split fc2 (two records instead of one; the asynchronous one adds to the site's
async count and its wait_ms only covers the host issue time, not work.wait() or the device-side communication). The
combination with H3_STAGE_OVERLAP has not been measured.

H3_DIT_NPUGRAPH=1 (default 0) captures the loop over the DiT blocks of the transformer as a torch.npu.NPUGraph,
one graph per distinct input key (shapes/strides/dtypes of the tensor inputs plus the host inputs), and replays
it after copying the five tensor inputs into static buffers; shapes the graphs do not cover run the engine
forward (see scripts/diagnose/h3_dit_npugraph.py). It wraps block.forward in place and adds a read-only
forward pre-hook on the transformer; the engine is not modified. Both ranks capture and replay together. A
capture/replay exception or a failed bitwise verification after capture writes a rank failure marker under
H3_DIT_NPUGRAPH_FAILDIR and exits the worker group (exit code 70) instead of falling back to eager; only routing
rejections run eager. It needs H3_NO_PROJ_SYNC=1 in effect (the projection cache must be the direct recompute
version) and exactly two ranks; H3_DEBUG_BLOCK_TIMING=1, H3_NORM_OPT=1, H3_NORM_TILED=1, H3_NO_MOD_ALLGATHER=1 and
H3_TP_OVERLAP=1 are refused until verified separately. Unmet guards log "H3_DIT_NPUGRAPH rank=<n> DISABLED ..." and the guard outcome is voted
across the two ranks, so either both ranks install or neither does; any other exception while installing raises
and fails the startup, because one rank eager and the other captured would deadlock the collectives. When the
switch is off this module is not imported.

H3_DIT_PP2=1 (default 0) splits the DiT blocks into two pipeline stages, one per rank, both full width
(TP=1): rank 0 runs blocks 0..N/2-1 and sends its hidden state to rank 1, which runs blocks N/2..N-1 and
the final layer and sends the velocity back, so the DiT makes no AllReduce/AllGather. Requests are run as
batches interleaved step by step (see scripts/diagnose/h3_dit_pp2.py; start.sh selects the API entry
scripts/diagnose/h3_dit_pp2_server.py and adds --max-num-seqs). It needs H3_NO_PROJ_SYNC=1 and exactly two
ranks. Unmet conditions, or a failure while building or wiring a stage, raise and fail the startup: the API
process already dispatches requests in batches, so falling back to the default path would fail multi-request waves.
When the switch is off this module is not imported.

H3_STAGE_OVERLAP=1 (default 0) overlaps the VAE decode of the first request of a two-request wave with the
text encoding of the second one (the decode runs on a thread and its own device stream; see
scripts/diagnose/h3_stage_overlap.py; start.sh selects the API entry scripts/diagnose/h3_dit_pp2_server.py
and adds --max-num-seqs 2). It is exclusive with H3_DIT_PP2. A failure while installing it raises and fails the
startup, because the API process already dispatches requests in batches. When the switch is off this module is
not imported.

H3_DEBUG_BLOCK_TIMING=1 (probe only) synchronizes around every DiT block and block attention
and prints "H3_BLK rank=<n> step= total=ms blocks=ms attn=ms seq=" per transformer forward.
H3_SYNC_AUDIT=1 (probe only) wraps the tensor reads (.item/.cpu/.tolist/.numpy, int()/float()/bool()),
torch.npu synchronize, torch.distributed / vLLM GroupCoordinator / PyHcclCommunicator collectives and
counts per call site (file:line:function) the calls, bytes and host wait per request, attributed to the
stage (text encode / denoise / denoise step / vae decode); see scripts/diagnose/h3_sync_audit.py.
H3_SYNC_AUDIT_REQUESTS=<n> (default 0 = unlimited) stops the audit after n requests per rank;
H3_SYNC_AUDIT_STEPS=1 adds the denoise step index to the detail lines. The audit changes no value;
its wait times include device queue draining and are not evidence of removable cost. When the switch is
off this module is not imported.
H3_DEBUG_ACT_DUMP=<dir> (probe only) saves the weights of DiT block H3_DEBUG_ACT_BLOCK
(default 25) and the inputs of its four Linears at step H3_DEBUG_ACT_STEP (default 1) to <dir>.
H3_STAGE_TIMING=1 (probe only) prints "H3_STAGE rank=0 stage=<s> wall_ms=<m> t=<epoch>" around
each pipeline stage (forward / encode_text / denoise / vae_decode); it adds no synchronization.

Host-memory controls for the 64 GiB evaluation container (all env-gated, none of
them may stop the service; every branch is logged):
- H3_DIT_DIRECT_NPU=1 (default): build the DiT under the NPU device context, so its
  weights are created on the target device and the checkpoint shards stream
  host->device tensor by tensor. The per-rank anonymous CPU copy of the DiT shard
  (~30.85 GB) never exists.
- H3_TE_PREBIND_PINNED=1 (default): before the Text Encoder checkpoint is read,
  rebind every offloaded encoder-block parameter to a view of one flat pinned host
  buffer laid out exactly like the layerwise hook's own buffer. The checkpoint then
  streams straight into that buffer and the hook adopts it instead of allocating a
  second host copy. Any layout mismatch falls back to the engine path unchanged.
- H3_TE_RESIDENT_LAYERS=k (start.sh default 32): keep the first k blocks of the largest
  encoder stack resident on the device instead of streaming them.
- H3_LOAD_STAGGER=1 (default 0): rank 1 waits for rank 0 to finish loading first.
- H3_MEM=1 (default): log cgroup host memory, process RSS and HBM counters at load
  and request boundaries as "H3_MEM rank=<n> stage=<s> ...".
"""
import functools
import hashlib
import inspect
import json
import os
import time
from itertools import chain
from pathlib import Path

VAE_SHA256 = "f1b48e07c2930c377da2fcfed1098743fef2f50636cec7b5e667d94bc312a390"
# id(tensor) -> (flat pinned buffer, element offset). The tensor objects live as
# long as the pipeline, so their ids stay stable for the life of the process.
_PREBOUND = {}
_MEM_RANK = None
_EXEC_COUNT = 0
_MEM_FIELDS = ("cg_usage_gb", "cg_limit_gb", "cg_max_gb", "cg_cache_gb", "failcnt", "oom_kill",
               "rss_gb", "anon_gb", "file_gb", "vmlock_gb", "hwm_gb", "hbm_used_gb", "hbm_total_gb")


def _maybe_install_dit_npugraph(pipeline, rank):
    """H3_DIT_NPUGRAPH=1: capture the DiT block loop as NPUGraphs; off means the module is not imported.

    Guards the module refuses log "H3_DIT_NPUGRAPH rank=<n> DISABLED ..." and return False; every
    other exception propagates so that the startup fails on both ranks instead of letting one rank
    replay a graph while the other runs eager.
    """
    if os.environ.get("H3_DIT_NPUGRAPH", "0") != "1":
        return False
    from scripts.diagnose import h3_dit_npugraph

    return h3_dit_npugraph.install(pipeline, rank)


def _install_block_timing(pipeline, rank):
    """H3_DEBUG_BLOCK_TIMING=1: per-step block/attention timings (probe only).

    Every DiT block and every block attention is synchronized around, so the
    printed times attribute one transformer forward to its blocks, the
    attention calls inside them and the remainder. The synchronization itself
    costs a few milliseconds per step; the numbers are for diagnosis only.
    """
    import time

    import torch

    transformer = pipeline.transformer
    if getattr(transformer.forward, "_h3_block_timing", False):
        return
    stats = {"blocks": 0.0, "attn": 0.0, "seq": None}

    def _pre(module, args, kwargs):
        torch.npu.synchronize()
        module._h3_t0 = time.perf_counter()

    def _block_post(module, args, output):
        torch.npu.synchronize()
        stats["blocks"] += time.perf_counter() - module._h3_t0

    def _attn_post(module, args, output):
        torch.npu.synchronize()
        stats["attn"] += time.perf_counter() - module._h3_t0
        query = args[0] if args else None
        if query is not None and stats["seq"] is None:
            stats["seq"] = tuple(query.shape)

    for block in transformer.blocks:
        block.register_forward_pre_hook(_pre, with_kwargs=True)
        block.register_forward_hook(_block_post)
        block.attn.register_forward_pre_hook(_pre, with_kwargs=True)
        block.attn.register_forward_hook(_attn_post)

    original = transformer.forward

    @functools.wraps(original)
    def _forward(*args, **kwargs):
        torch.npu.synchronize()
        start = time.perf_counter()
        stats.update(blocks=0.0, attn=0.0, seq=None)
        result = original(*args, **kwargs)
        torch.npu.synchronize()
        total = (time.perf_counter() - start) * 1e3
        print(f"H3_BLK rank={rank} step={kwargs.get('pdd_step')} total={total:.1f}ms "
              f"blocks={stats['blocks'] * 1e3:.1f}ms attn={stats['attn'] * 1e3:.1f}ms seq={stats['seq']}",
              flush=True)
        return result

    _forward._h3_block_timing = True
    transformer.forward = _forward


def _install_stage_timing(pipeline, rank):
    """H3_STAGE_TIMING=1: host wall time of each pipeline stage (rank 0 only)."""
    if rank != 0:
        return

    def _shapes(value, depth=0):
        """收集参数里张量的形状(最多下钻两层), 用于把分段耗时和序列长度对上。"""
        import torch

        shapes = []
        if isinstance(value, torch.Tensor):
            shapes.append(tuple(value.shape))
        elif depth < 2 and isinstance(value, (tuple, list)):
            for item in value[:8]:
                shapes.extend(_shapes(item, depth + 1))
        return shapes

    def timed(name, method):
        @functools.wraps(method)
        def wrapper(*args, **kwargs):
            begin = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                # 只在诊断开关下多打印形状: 把 denoise / encode_text 的耗时和序列长度对应起来
                extra = ""
                if name in ("denoise", "encode_text"):
                    shapes = _shapes(args) + _shapes(list(kwargs.values()))
                    extra = f" shapes={shapes[:6]}"
                print(f"H3_STAGE rank={rank} stage={name} wall_ms={(time.perf_counter() - begin) * 1e3:.1f} "
                      f"t={time.time():.3f}{extra}", flush=True)
        return wrapper

    for name, owner, attribute in (("forward", pipeline, "forward"), ("encode_text", pipeline, "_encode_text"),
                                   ("denoise", pipeline, "_denoise"), ("vae_decode", pipeline.vae, "decode_latent")):
        setattr(owner, attribute, timed(name, getattr(owner, attribute)))
    print(f"H3_STAGE_TIMING rank={rank} ENABLED", flush=True)


def _install_sp176_release(pipeline, rank):
    """Validate before mutation; incomplete delivery keeps the original engine."""
    if os.environ.get('H3_SP176', '1') != '1':
        print(f'SP176 rank={rank} disabled', flush=True)
        return
    import hashlib
    import importlib
    import sys
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    group = get_tp_group().device_group
    transformer = pipeline.transformer
    device = transformer.blocks[0].norm1.weight.device
    expected = {'sp176_body.py': '284a32a848dec63944ae5eecba7c41b9d26daf819ce2317374abc2f6efb6348b', 'sp176_guard.py': 'c9611610dcb95cac0a29559c1fb7d65a0b1c70fd307cd8d3494892b4020acdb2', 'sp176_install.py': '32d3013162cb60df339a44fb9d9b5007a31dcd36528e6624fc7e44f4ee3dcf1b', 'sp176_ops.py': 'af4f254d8e6b414da4110522ada724b5b0dde48076c2020aafb318402f214a3c'}
    base = (Path(__file__).resolve().parent / 'sp176').resolve()
    accepted, reason, installer = False, 'source_or_dependency', None
    try:
        if os.environ.get('H3_LASER_DIAG', '0') == '1' or os.environ.get('H3_DEBUG_ACT_DUMP', '').strip():
            raise ValueError('incompatible configuration')
        for name, digest in expected.items():
            file = base / name
            assert file.is_file() and file.resolve().parent == base
            assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
        sys.path.insert(0, str(base))
        guard = importlib.import_module('sp176_guard')
        installer = importlib.import_module('sp176_install')
        for name in ('sp176_guard', 'sp176_install', 'sp176_body', 'sp176_ops'):
            assert Path(sys.modules[name].__file__).resolve() == base / (name + '.py')
        accepted = guard.model_ok(transformer, rank)
        reason = 'model_contract'
    except Exception as error:
        reason = type(error).__name__
    vote = torch.tensor([int(not accepted)], dtype=torch.int32, device=device)
    dist.all_reduce(vote, group=group)
    if vote.item():
        print(f'SP176 rank={rank} factory fallback preinstall={reason}', flush=True)
        return
    # An exception after installation starts must propagate; never retry a partial mutation.
    installer.install(rank, pipeline)


def _install_activation_dump(pipeline, rank):
    """H3_DEBUG_ACT_DUMP=<dir>: dump one block's Linear weights and the inputs of one
    denoise step (probe only). H3_DEBUG_ACT_BLOCK selects the block (default 25) and
    H3_DEBUG_ACT_STEP the 0-based step (default 1)."""
    import torch

    directory = os.environ.get("H3_DEBUG_ACT_DUMP", "").strip()
    if not directory:
        return
    index = int(os.environ.get("H3_DEBUG_ACT_BLOCK", "25"))
    step_wanted = int(os.environ.get("H3_DEBUG_ACT_STEP", "1"))
    block = pipeline.transformer.blocks[index]
    linears = {"qkv": block.attn.qkv_proj, "out": block.attn.out_proj,
               "fc1": block.mlp.fc1, "fc2": block.mlp.fc2}
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({kind: linear.weight.detach().to("cpu", copy=True) for kind, linear in linears.items()},
               out_dir / f"rank{rank}_block{index}_weights.pt")
    state = {"step": None, "done": False}

    def _record(module, args, kwargs):
        state["step"] = kwargs.get("pdd_step")

    def _dump(kind):
        def hook(module, args):
            if state["done"] or state["step"] != step_wanted:
                return
            x = args[0].detach().to("cpu", copy=True)
            torch.save(x, out_dir / f"rank{rank}_block{index}_step{step_wanted}_{kind}_x.pt")
            print(f"H3_ACT_DUMP rank={rank} block={index} step={step_wanted} kind={kind} "
                  f"shape={tuple(x.shape)} dtype={x.dtype}", flush=True)
            if kind == "fc2":
                state["done"] = True
        return hook

    pipeline.transformer.register_forward_pre_hook(_record, with_kwargs=True)
    for kind, linear in linears.items():
        linear.register_forward_pre_hook(_dump(kind))


def _set_vae_tile_size(pipeline, rank):
    """H3_VAE_TILE_SIZE: decode tile edge in pixels; the released 64px minimum overlap stays.

    The tile edge is a service parameter: every tile still runs the complete VAE
    decoder and the tiles are blended over their overlaps. The value is only
    applied to the loaded module; weights and the model directory are untouched.
    """
    requested = int(os.environ.get("H3_VAE_TILE_SIZE", "256") or 256)
    vae = pipeline.vae
    original = int(vae.tile_size)
    try:
        ratio = 16  # MINIMAX_H3_IMAGE_VAE_RATIO: the latent-to-pixel patch of the decoder
        if requested % ratio or requested < int(vae.tile_overlap_min) + ratio:
            raise ValueError(f"H3_VAE_TILE_SIZE must be a multiple of {ratio} and >= "
                             f"{int(vae.tile_overlap_min) + ratio}, got {requested}")
        if requested == original:
            print(f"H3_VAE_TILE rank={rank} tile={original} source=released-config", flush=True)
            return
        from vllm_omni.diffusion.models.minimax_h3 import image_vae

        vae.tile_size = requested
        starts, _, overlaps = image_vae._split_tiles(4096, requested, int(vae.tile_overlap_min))
        print(f"H3_VAE_TILE rank={rank} tile={requested} overlap_min={int(vae.tile_overlap_min)} "
              f"tiles_at_4096={len(starts) ** 2} overlap_px={sorted(set(overlaps))}", flush=True)
    except Exception as error:  # optional setting: a bad value keeps the released tile grid
        vae.tile_size = original
        print(f"H3_VAE_TILE rank={rank} KEEP_DEFAULT tile={original} {type(error).__name__}: {error}", flush=True)


def _install_vae_tile_batch(pipeline, rank):
    """H3_VAE_TILE_BATCH: run VAE decode tiles in batches along the batch axis (default 32).

    Every tile still runs the complete decoder with the released 64px overlaps; batching
    only groups independent tiles into one forward pass (attention never crosses tiles),
    so per-tile computation is unchanged. The released round-robin rank assignment and
    all_gather are kept for TP. An invalid or failing setting keeps the released path.
    """
    batch = int(os.environ.get("H3_VAE_TILE_BATCH", "32") or 0)
    if batch <= 1:
        print(f"H3_VAE_BATCH rank={rank} DISABLED batch={batch}", flush=True)
        return
    try:
        import torch

        from vllm_omni.diffusion.models.minimax_h3 import image_vae

        original = image_vae._run_tiles
        if getattr(original, "_h3_batched", False):
            return
        # 解码入口绑定: decode_latent 调用的是 self._decode_tile, 这里在安装时取同一个属性(不按函数名判断),
        # 运行期按底层函数对象识别解码调用; 属性不存在时明确禁用, 不静默退回逐块解码。
        decode_tile = getattr(pipeline.vae, "_decode_tile", None)
        if decode_tile is None:
            print(f"H3_VAE_BATCH rank={rank} DISABLED vae._decode_tile not found", flush=True)
            return
        decode_func = getattr(decode_tile, "__func__", decode_tile)
        stats = {"printed": set(), "calls": 0}

        def _run_local(tiles, fn):
            outputs = []
            index = 0
            while index < len(tiles):
                shape = tiles[index].shape
                end = index
                while end < len(tiles) and tiles[end].shape == shape and end - index < batch:
                    end += 1
                chunk = torch.cat(tiles[index:end], dim=0)
                outputs.extend(piece.unsqueeze(0) for piece in fn(chunk).unbind(0))
                index = end
            return outputs

        def _counted(fn):
            def call(tile):
                stats["calls"] += 1
                return fn(tile)

            return call

        @functools.wraps(original)
        def _run_tiles_batched(tiles, fn, group):
            if getattr(fn, "__func__", fn) is not decode_func:
                return original(tiles, fn, group)
            stats["calls"] = 0
            world, local_rank = image_vae._group_world(group)
            if world == 1 or len(tiles) < world:
                result = _run_local(tiles, _counted(fn))
            else:
                mine = [tiles[index] for index in range(local_rank, len(tiles), world)]
                local = _run_local(mine, _counted(fn))
                shape, dtype = local[0].shape, local[0].dtype
                if any(output.shape != shape or output.dtype != dtype for output in local):
                    raise ValueError("MiniMax H3 image VAE tiles must share one output shape")
                per_rank = -(-len(tiles) // world)
                stacked = local[0].new_zeros((per_rank, *shape))
                torch.stack(local, out=stacked[: len(local)])
                gathered = stacked.new_empty((world * per_rank, *shape))
                import torch.distributed as dist

                dist.all_gather_into_tensor(gathered, stacked, group=group)
                result = [gathered[(index % world) * per_rank + index // world] for index in range(len(tiles))]
            # 每种分块数打印一次(预热请求与 4096 请求的分块数不同), 只读计数器, 不做设备同步
            if len(tiles) not in stats["printed"]:
                stats["printed"].add(len(tiles))
                print(f"H3_VAE_BATCH_STATS rank={rank} tiles={len(tiles)} decoder_calls={stats['calls']} batch={batch}",
                      flush=True)
            return result

        _run_tiles_batched._h3_batched = True
        image_vae._run_tiles = _run_tiles_batched
        print(f"H3_VAE_BATCH rank={rank} ENABLED batch={batch} overlap_min={int(pipeline.vae.tile_overlap_min)}",
              flush=True)
    except Exception as error:  # optional speedup: the released per-tile path stays usable
        print(f"H3_VAE_BATCH rank={rank} DISABLED {type(error).__name__}: {error}", flush=True)


def _read_int(path):
    try:
        with open(path) as handle:
            return int(handle.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _read_key_values(path):
    values = {}
    try:
        with open(path) as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    values[parts[0].rstrip(":")] = int(parts[1])
    except OSError:
        pass
    return values


def _gb(value):
    return "na" if value is None else f"{value / 2**30:.1f}"


def _gb_kib(value):
    return "na" if value is None else f"{value / 2**20:.1f}"


def _mem_snapshot():
    """cgroup v1/v2 host memory, process RSS and HBM; every field may be missing."""
    if _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes") is not None:
        base = "/sys/fs/cgroup/memory/memory."
        limit = _read_int(base + "limit_in_bytes")
        usage = _read_int(base + "usage_in_bytes")
        peak = _read_int(base + "max_usage_in_bytes")
        failcnt = _read_int(base + "failcnt")
        cache = _read_key_values(base + "stat").get("cache")
        oom = _read_key_values(base + "oom_control").get("oom_kill")
    else:
        limit = _read_int("/sys/fs/cgroup/memory.max")
        usage = _read_int("/sys/fs/cgroup/memory.current")
        peak = _read_int("/sys/fs/cgroup/memory.peak")
        events = _read_key_values("/sys/fs/cgroup/memory.events")
        failcnt = events.get("max")
        oom = events.get("oom_kill")
        cache = _read_key_values("/sys/fs/cgroup/memory.stat").get("file")
    status = _read_key_values("/proc/self/status")
    hbm_used = hbm_total = None
    try:
        import torch

        free, total = torch.npu.mem_get_info()
        hbm_used, hbm_total = total - free, total
    except Exception:
        pass
    return dict(cg_usage_gb=_gb(usage), cg_limit_gb=_gb(limit), cg_max_gb=_gb(peak),
                cg_cache_gb=_gb(cache), failcnt=failcnt, oom_kill=oom,
                rss_gb=_gb_kib(status.get("VmRSS")), anon_gb=_gb_kib(status.get("RssAnon")),
                file_gb=_gb_kib(status.get("RssFile")), vmlock_gb=_gb_kib(status.get("VmLck")),
                hwm_gb=_gb_kib(status.get("VmHWM")), hbm_used_gb=_gb(hbm_used),
                hbm_total_gb=_gb(hbm_total))


def _mem_log(stage):
    if os.environ.get("H3_MEM", "1") != "1":
        return
    try:
        fields = _mem_snapshot()
    except Exception as error:
        print(f"H3_MEM rank={_MEM_RANK} stage={stage} ERROR {type(error).__name__}: {error}", flush=True)
        return
    ordered = " ".join(f"{key}={fields[key]}" for key in _MEM_FIELDS)
    print(f"H3_MEM rank={_MEM_RANK} stage={stage} {ordered}", flush=True)


def _malloc_trim():
    try:
        import ctypes

        return bool(ctypes.CDLL("libc.so.6").malloc_trim(0))
    except Exception:
        return False


def _mem_maps(top=6):
    """一次性只读诊断: 进程里最大的几块匿名映射(RSS), 用来区分堆内保留与整块常驻分配。"""
    if os.environ.get("H3_MEM_MAPS", "1") != "1":
        return
    try:
        rows = []
        name = ""
        with open("/proc/self/smaps") as handle:
            for line in handle:
                fields = line.split()
                # 映射头: 起止地址 + 权限 + 偏移 + 设备 + inode + 可选路径名
                if len(fields) >= 5 and "-" in fields[0] and len(fields[1]) == 4 and fields[1][3] in ("p", "s"):
                    path = fields[5] if len(fields) > 5 else ""
                    # 文件映射(含已删除文件)与可执行代码段不计入匿名内存
                    name = "file" if path.startswith("/") or fields[1][2] == "x" else (path or "anon")
                elif fields and fields[0] == "Rss:" and name != "file":
                    rows.append((int(fields[1]), name))
        if not rows:
            return
        rows.sort(reverse=True)
        total = sum(rss for rss, _ in rows) / 2**20
        parts = " ".join(f"{rss / 2**20:.1f}GiB:{name}" for rss, name in rows[:top] if rss)
        print(f"H3_MEM rank={_MEM_RANK} maps anon_rss_gb={total:.1f} top=[{parts}]", flush=True)
    except Exception as error:
        print(f"H3_MEM rank={_MEM_RANK} maps ERROR {type(error).__name__}: {error}", flush=True)


def _install_dit_direct_npu(rank, device):
    """Create DiT weights on the device so checkpoint shards stream host->device."""
    if os.environ.get("H3_DIT_DIRECT_NPU", "1") != "1":
        return
    import torch

    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer

    model_cls = minimax_h3_transformer.MiniMaxH3DiTModel
    original = model_cls.__init__
    if getattr(original, "_h3_direct_npu", False):
        return

    @functools.wraps(original)
    def wrapper(self, *args, **kwargs):
        try:
            with torch.device(device):
                return original(self, *args, **kwargs)
        except Exception as error:  # optional control: the engine's CPU build stays usable
            print(f"H3_DIT_DIRECT_NPU rank={rank} RETRY_CPU {type(error).__name__}: {error}", flush=True)
            return original(self, *args, **kwargs)

    wrapper._h3_direct_npu = True
    model_cls.__init__ = wrapper
    print(f"H3_DIT_DIRECT_NPU rank={rank} ENABLED device={device}", flush=True)


def _prebind_ok(spec):
    value = spec.value
    return (value.device.type == "cpu" and not hasattr(value, "to_local") and value.numel() > 0
            and value._base is None and value.storage_offset() == 0 and value.is_contiguous())


def _resident_split(block_groups):
    """Split (ring groups, resident blocks) for H3_TE_RESIDENT_LAYERS."""
    ring = [list(group) for group in block_groups]
    count = int(os.environ.get("H3_TE_RESIDENT_LAYERS", "0") or 0)
    if count <= 0 or not ring:
        return ring, []
    main = max(range(len(ring)), key=lambda index: len(ring[index]))
    if len(ring[main]) - count < 2:
        return ring, []
    resident = ring[main][:count]
    ring[main] = ring[main][count:]
    return ring, resident


def _prebind_encoder_blocks(pipeline, rank):
    """Point offloaded encoder-block parameters at flat pinned buffers before loading."""
    import torch

    from vllm_omni.diffusion.offloader.component_utils import get_encoder_block_groups
    from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery
    from vllm_omni.diffusion.offloader.offload_plan import get_offload_plan
    from vllm_omni.diffusion.offloader.tensor_utils import (
        describe_tensor_storage,
        group_named_tensors_by_dtype,
        set_tensor_storage,
    )

    if _PREBOUND:
        return
    pin = os.environ.get("H3_TE_PINNED", "1") == "1"
    discovered = ModuleDiscovery.discover(pipeline)
    plan = get_offload_plan(pipeline)
    groups = []
    for module, name in zip(discovered.encoders, discovered.encoder_names):
        groups.extend(get_encoder_block_groups(module, name, plan))
    ring, resident = _resident_split(groups)
    prebound = skipped = 0
    gigabytes = 0.0
    for block in (block for group in ring for block in group):
        params = dict(block.named_parameters())
        bufs = dict(block.named_buffers())
        grouped = group_named_tensors_by_dtype(params, bufs)
        if not grouped:
            continue
        specs_by_dtype = {dtype: describe_tensor_storage(named) for dtype, named in grouped.items()}
        if not all(_prebind_ok(spec) for specs in specs_by_dtype.values() for spec in specs):
            skipped += 1
            continue
        try:
            for dtype, specs in specs_by_dtype.items():
                total = sum(spec.storage_numel for spec in specs)
                if total == 0:
                    continue
                flat = torch.empty(total, dtype=dtype, device="cpu", pin_memory=pin)
                offset = 0
                for spec in specs:
                    view = torch.as_strided(flat[offset : offset + spec.storage_numel],
                                            size=spec.value.shape, stride=spec.stride)
                    set_tensor_storage(spec.target, view)
                    _PREBOUND[id(spec.target)] = (flat, offset)
                    offset += spec.storage_numel
                gigabytes += total * flat.element_size() / 2**30
            prebound += 1
        except Exception as error:  # optional control: the engine copies weights its own way
            for target in (*params.values(), *bufs.values()):
                _PREBOUND.pop(id(target), None)
            skipped += 1
            print(f"H3_TE_PREBIND rank={rank} BLOCK_SKIP {type(error).__name__}: {error}", flush=True)
    print(f"H3_TE_PREBIND rank={rank} blocks={prebound} skipped={skipped} resident={len(resident)} "
          f"pinned_gb={gigabytes:.2f} pin={int(pin)}", flush=True)
    return resident


def _inventory(model):
    return (value for _, value in chain(
        model.named_parameters(remove_duplicate=False),
        model.named_buffers(remove_duplicate=False)))


def _log_host_owner(rank, stage, model=None, resident=None):
    if os.environ.get("H3_MEM_RESIDENT", "0") == "1":
        import torch
        from scripts.diagnose import h3_mem_resident

        h3_mem_resident.diagnose(
            rank, stage, resident, torch_module=torch,
            all_tensors=_inventory(model) if model is not None else None)

    if os.environ.get("H3_MEM_OWNER", "0") == "1":
        from scripts.diagnose import h3_mem_owner

        h3_mem_owner.diagnose(rank, stage, _PREBOUND)


def _adopt_prebound(params, bufs):
    """Reuse the prebound buffers as the hook's host masters, or return None."""
    from vllm_omni.diffusion.offloader.tensor_utils import (
        clear_tensor_storage,
        describe_tensor_storage,
        group_named_tensors_by_dtype,
        tensor_storage_metadata,
    )

    grouped = group_named_tensors_by_dtype(params, bufs)
    flats = {}
    metadata = {}
    targets = []
    for dtype, named in grouped.items():
        specs = describe_tensor_storage(named)
        total = sum(spec.storage_numel for spec in specs)
        if total == 0:
            continue
        flat = None
        entries = []
        offset = 0
        for spec in specs:
            entry = _PREBOUND.get(id(spec.target))
            if entry is None:
                return None
            candidate, entry_offset = entry
            if candidate.dtype != dtype or candidate.numel() != total or entry_offset != offset:
                return None
            if flat is None:
                flat = candidate
            elif candidate is not flat:
                return None
            if spec.value.data_ptr() != flat.data_ptr() + offset * flat.element_size():
                return None
            entries.append((spec, offset))
            offset += spec.storage_numel
        for spec, spec_offset in entries:
            metadata.setdefault(dtype, []).append(tensor_storage_metadata(spec, spec_offset, include_device=True))
            targets.append(spec.target)
        flats[dtype] = flat
    if not flats:
        return None
    clear_tensor_storage(targets)
    return flats, metadata


def _install_te_prebind(rank, device):
    """Wrap the loader so prebinding runs after construction and before any copy."""
    if os.environ.get("H3_TE_PREBIND_PINNED", "1") != "1":
        return
    from vllm_omni.diffusion.model_loader import diffusers_loader

    loader_cls = diffusers_loader.DiffusersPipelineLoader
    original = loader_cls.load_weights
    if getattr(original, "_h3_prebind", False):
        return

    @functools.wraps(original)
    def wrapper(loader_self, model, *args, **kwargs):
        resident = None
        try:
            resident = _prebind_encoder_blocks(model, rank)
        except Exception as error:  # optional control: the engine builds its own host copy
            print(f"H3_TE_PREBIND rank={rank} SKIPPED {type(error).__name__}: {error}", flush=True)
        _log_host_owner(rank, "before-checkpoint", model, resident)
        if os.environ.get("H3_TE_EARLY_DEVICE", "0") == "1":
            import torch
            from vllm_omni.diffusion.offloader.tensor_utils import set_tensor_storage
            from scripts.diagnose.h3_te_early import early_resident_to_device

            if not resident:
                raise RuntimeError("H3_TE_EARLY_DEVICE requires a resident TE group")
            moved = early_resident_to_device(
                resident, device, rank, all_tensors=_inventory(model),
                set_tensor_storage=set_tensor_storage, torch_module=torch)
            if not moved["weights"]:
                raise RuntimeError("H3_TE_EARLY_DEVICE found no eligible matrices")
        result = original(loader_self, model, *args, **kwargs)
        _log_host_owner(rank, "after-checkpoint")
        return result

    wrapper._h3_prebind = True
    loader_cls.load_weights = wrapper
    print(f"H3_TE_PREBIND rank={rank} ENABLED", flush=True)


def _install_to_cpu_adoption(rank):
    """Let LayerwiseOffloadHook._to_cpu adopt prebound buffers instead of re-copying."""
    if os.environ.get("H3_TE_PREBIND_PINNED", "1") != "1":
        return
    from vllm_omni.diffusion.offloader import layerwise_backend

    hook_cls = layerwise_backend.LayerwiseOffloadHook
    original = hook_cls.__dict__["_to_cpu"]
    original = original.__func__ if isinstance(original, staticmethod) else original
    if getattr(original, "_h3_adopt", False):
        return

    @functools.wraps(original)
    def patched(params, bufs, pin_memory=True):
        adopted = None
        if _PREBOUND:
            try:
                adopted = _adopt_prebound(params, bufs)
            except Exception as error:
                print(f"H3_TE_PREBIND rank={rank} ADOPT_ERROR {type(error).__name__}: {error}", flush=True)
        if adopted is None:
            return original(params, bufs, pin_memory)
        flats, metadata = adopted
        tensors = sum(len(items) for items in metadata.values())
        size = sum(flat.numel() * flat.element_size() for flat in flats.values())
        print(f"H3_TE_PREBIND rank={rank} ADOPTED tensors={tensors} gb={size / 2**30:.2f}", flush=True)
        return flats, metadata

    patched._h3_adopt = True
    hook_cls._to_cpu = staticmethod(patched)
    print(f"H3_TE_PREBIND rank={rank} ADOPTION_READY", flush=True)


def _install_te_resident_layers(rank):
    """Keep H3_TE_RESIDENT_LAYERS blocks of the largest encoder stack on the device."""
    if int(os.environ.get("H3_TE_RESIDENT_LAYERS", "0") or 0) <= 0:
        return
    from vllm_omni.diffusion.offloader import layerwise_backend

    original = layerwise_backend.enable_plan_encoder_layerwise_offload
    if getattr(original, "_h3_resident", False):
        return

    @functools.wraps(original)
    def wrapper(component, *, device, stream, pin_memory):
        module = component.module
        if getattr(module, "_omni_layerwise_enabled", False):
            return True
        ring, resident = _resident_split([list(stack.blocks) for stack in component.stacks])
        if not resident:
            return original(component, device=device, stream=stream, pin_memory=pin_memory)
        hooks = []
        hooked = []
        try:
            for blocks in ring:
                group_hooks = layerwise_backend._install_layerwise_hook_group(blocks, device, stream, pin_memory)
                hooks.extend(group_hooks)
                hooked.extend(blocks)
            if not component.on_demand:
                # Non-staged components keep everything outside the ring on the device.
                layerwise_backend.move_non_block_state_to_device(module, ring, device)
            else:
                # A per-request staged component stages only its non-block state,
                # so the resident blocks are moved here to keep them off the host.
                from vllm_omni.diffusion.offloader import tensor_utils

                for block in resident:
                    for tensor in chain(block.parameters(), block.buffers()):
                        local = tensor.to_local() if tensor_utils.is_dtensor(tensor) else tensor
                        if local.device != device:
                            tensor_utils.set_tensor_storage(tensor, local.to(device, non_blocking=True))
        except BaseException as error:
            layerwise_backend.run_cleanup_steps(
                [("restoring a partially installed encoder block", hook.restore_next_block) for hook in hooks]
                + [("removing a partially installed encoder hook",
                    lambda block=block: layerwise_backend.remove_block_hook(block)) for block in hooked]
            )
            print(f"H3_TE_RESIDENT rank={rank} FAILED {type(error).__name__}: {error}; using the engine ring",
                  flush=True)
            return original(component, device=device, stream=stream, pin_memory=pin_memory)
        layerwise_backend.set_encoder_layerwise_state(module, hooks, ring)
        print(f"H3_TE_RESIDENT rank={rank} resident={len(resident)} "
              f"ring={[len(group) for group in ring]}", flush=True)
        return True

    wrapper._h3_resident = True
    layerwise_backend.enable_plan_encoder_layerwise_offload = wrapper
    print(f"H3_TE_RESIDENT rank={rank} ENABLED layers={os.environ['H3_TE_RESIDENT_LAYERS']}", flush=True)


def _stagger_marker():
    return Path(os.environ.get("H3_LOAD_STAGGER_DIR", "/tmp")) / f"h3_load_stagger.{os.getppid()}.rank0_done"


def _stagger_begin(rank):
    if os.environ.get("H3_LOAD_STAGGER", "0") != "1":
        return
    marker = _stagger_marker()
    if rank == 0:
        try:
            marker.unlink()
        except FileNotFoundError:
            pass
        return
    timeout = float(os.environ.get("H3_LOAD_STAGGER_TIMEOUT_S", "600"))
    start = time.time()
    while not marker.exists() and time.time() - start < timeout:
        time.sleep(2)
    print(f"H3_LOAD_STAGGER rank={rank} waited_s={time.time() - start:.0f} "
          f"rank0_done={marker.exists()}", flush=True)


def _stagger_done(rank):
    if os.environ.get("H3_LOAD_STAGGER", "0") != "1" or rank != 0:
        return
    try:
        _stagger_marker().write_text("ok\n")
    except OSError as error:
        print(f"H3_LOAD_STAGGER rank={rank} MARK_FAILED {error}", flush=True)


class ReleaseWorkerExtension:
    def load_model(self, *args, **kwargs):
        global _MEM_RANK
        _MEM_RANK = self.rank
        _mem_log("load-begin")
        if os.environ.get("H3_NFS220", "0") == "1" and os.environ.get("H3_LOAD_STAGGER", "0") == "1":
            raise RuntimeError("NFS220 cannot run with H3_LOAD_STAGGER")
        # H3_DIT_PP2=1: DiT 必须在构造之前按流水级武装。开关关闭时不导入模块, 默认路径不变。
        pp2_enabled = os.environ.get("H3_DIT_PP2", "0") == "1"
        if pp2_enabled:
            from scripts.diagnose import h3_dit_pp2

            reason = h3_dit_pp2.install_before_load(self.rank)
            if reason is not None:
                # API 进程已按成批下发: 半武装的降级路径会在多请求波上失败, 所以让启动失败。
                raise RuntimeError(f"H3_DIT_PP2 rank={self.rank} 无法启用: {reason}")
        try:
            _stagger_begin(self.rank)
        except Exception as error:  # optional control: the engine path must stay usable
            print(f"H3_MEM_SETUP rank={self.rank} H3_LOAD_STAGGER SKIPPED {type(error).__name__}: {error}", flush=True)
        # 每个主机内存/TE 常驻优化独立安装: 前一个失败不跳过后面的。
        for name, install in (
            ("H3_DIT_DIRECT_NPU", lambda: _install_dit_direct_npu(self.rank, self.model_runner.device)),
            ("H3_TE_PREBIND_PINNED", lambda: _install_te_prebind(self.rank, self.model_runner.device)),
            ("H3_TE_PREBIND_PINNED(to_cpu)", lambda: _install_to_cpu_adoption(self.rank)),
            ("H3_TE_RESIDENT_LAYERS", lambda: _install_te_resident_layers(self.rank)),
        ):
            try:
                install()
            except Exception as error:  # optional controls: the engine path must stay usable
                print(f"H3_MEM_SETUP rank={self.rank} {name} SKIPPED {type(error).__name__}: {error}", flush=True)
        if os.environ.get("H3_NFS220", "0") == "1":
            if os.environ.get("H3_LOAD_STAGGER", "0") == "1":
                raise RuntimeError("NFS220 cannot run with H3_LOAD_STAGGER")
            from scripts.diagnose.nfs220_hook import install as install_nfs220
            install_nfs220()
        result = super().load_model(*args, **kwargs)
        _mem_log("loaded")
        _log_host_owner(self.rank, "before-gc")
        _stagger_done(self.rank)
        try:
            dit_device = next(self.model_runner.pipeline.transformer.parameters()).device
        except Exception as error:
            dit_device = f"unknown({type(error).__name__})"
        print(f"H3_DIT_DIRECT_NPU rank={self.rank} dit_device={dit_device}", flush=True)
        # 加载期的主机暂存张量可能落在引用环里, 只等自动垃圾回收会让 14 GiB 级别的内存在部分 rank 上常驻:
        # 先回收循环垃圾, 再把空闲页归还给系统。
        import gc

        gc.collect()
        if _malloc_trim():
            _mem_log("trimmed")
        if os.environ.get("H3_HOST_ALLOC", "0") in ("stats", "purge"):
            from scripts.diagnose import h3_host_alloc

            h3_host_alloc.diagnose(rank=self.rank, stage="after-gc")
        if os.environ.get("H3_PIN_STATS", "0") == "1":
            from scripts.diagnose import h3_pinned_stats

            h3_pinned_stats.diagnose(rank=self.rank, stage="after-gc")
        _log_host_owner(self.rank, "after-gc")
        _mem_maps()
        from vllm_omni.diffusion.models.minimax_h3 import image_vae
        pipeline = self.model_runner.pipeline
        path = Path(image_vae.__file__).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        dtypes = {str(t.dtype) for module in (pipeline.vae.decoder, pipeline.vae.post_quant_conv)
                  for t in (*module.parameters(), *module.buffers()) if t.is_floating_point()}
        if digest != VAE_SHA256 or dtypes != {"torch.float32"} or pipeline._vae_cuda_graph:
            raise RuntimeError("Release requires the audited FP32 VAE implementation and eager decoding")
        print("H3_RELEASE_IDENTITY " + json.dumps(dict(rank=self.rank, vae=str(path),
            sha256=digest, master_dtypes=sorted(dtypes)), separators=(",", ":")), flush=True)
        _set_vae_tile_size(pipeline, self.rank)
        _install_vae_tile_batch(pipeline, self.rank)
        if os.environ.get("H3_NORM_TILED", "0") == "1":
            try:
                from scripts.diagnose import h3_norm_kernels

                h3_norm_kernels.install(self.rank, int(pipeline.transformer.hidden_size))
            except Exception as error:  # optional speedup: the shipped kernels stay usable
                print(f"H3_NORM_TILED rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        if os.environ.get("H3_NO_PROJ_SYNC", "0") == "1":
            try:
                from scripts.diagnose import h3_proj_sync

                h3_proj_sync.install(pipeline.transformer.adaln_cache, self.rank)
            except Exception as error:  # optional speedup: the shipped projection cache stays usable
                print(f"H3_NO_PROJ_SYNC rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        else:
            print(f"H3_NO_PROJ_SYNC rank={self.rank} DISABLED env=0", flush=True)
        # H3_NO_MOD_ALLGATHER=1: 50 个 block 的调制投影本地结果堆成一个张量, 每步只做 1 次 AllGather。
        # 守卫未通过或逐位核对不一致时由模块打印 DISABLED 并返回 False(两个 rank 结论一致); 其它异常直接抛出。
        if os.environ.get("H3_NO_MOD_ALLGATHER", "0") == "1":
            try:
                from scripts.diagnose import h3_mod_allgather

                h3_mod_allgather.install(pipeline.transformer, self.rank)
            except Exception as error:  # 模块内部的守卫与核对不会走到这里; 这里只兜住导入等安装前错误
                print(f"H3_NO_MOD_ALLGATHER rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        else:
            print(f"H3_NO_MOD_ALLGATHER rank={self.rank} DISABLED env=0", flush=True)
        if os.environ.get("H3_ATTN_FUSED_PREPOST", "0") == "1":
            try:
                from scripts.diagnose import h3_attn_layout

                h3_attn_layout.install()
            except Exception as error:  # optional speedup: the shipped attention path stays usable
                print(f"H3_ATTN_FUSED_PREPOST rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        if os.environ.get("H3_QK_FUSED", "0") == "1":
            try:
                from scripts.diagnose import h3_qk_fused

                h3_qk_fused.install(self.rank, dit_device)
            except Exception as error:  # optional speedup: the engine q/k chain stays usable
                print(f"H3_QK_FUSED rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        if os.environ.get("H3_NORM_OPT", "0") == "1":
            try:
                from scripts.diagnose import h3_norm_opt

                # eps 是 RMS 内核的编译期常量(与出厂内核相同): 用服务自己的 norm_eps 预编译, 首个请求不再触发编译。
                h3_norm_opt.install(self.rank, dit_device, pipeline.transformer.blocks[0].norm1.variance_epsilon)
            except Exception as error:  # optional speedup: the engine kernels stay usable
                print(f"H3_NORM_OPT rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        if os.environ.get("H3_CROSS_GATE", "0") == "1":
            from scripts.diagnose import h3_cross_gate

            h3_cross_gate.install(pipeline.transformer, self.rank)
        if os.environ.get("H3_DIT_NZ", "0") == "1":
            from scripts.diagnose import h3_nz
            h3_nz.install(pipeline, self.rank)
        if os.environ.get("H3_TP_OVERLAP", "0") == "1":
            # 安装结论由两个 rank 投票得出, 不会出现一边分块、一边整块的集合通信错配。
            from scripts.diagnose import h3_tp_overlap

            h3_tp_overlap.install(self.rank, pipeline)
        if os.environ.get("H3_COLUMN_ROWS") == "1":
            from scripts.diagnose import column_rows
            column_rows.install(pipeline, self.rank)
        # H3_DIT_NPUGRAPH=1: DiT block 循环按输入形状捕获为 NPUGraph。守卫未通过由模块打印 DISABLED 并返回 False;
        # 其它异常直接抛出: 一个 rank 入图、另一个 rank 走 eager 会让集合通信挂死, 所以让启动失败(两个 rank 同时失败)。
        _maybe_install_dit_npugraph(pipeline, self.rank)
        if pp2_enabled:
            # PP=2 接线失败必须让服务启动失败: 两个 rank 必须同时处于同一协议, 否则会挂死。
            h3_dit_pp2.install_pipeline(pipeline, self.rank)
        if os.environ.get("H3_STAGE_OVERLAP", "0") == "1":
            # API 进程已按成批下发: 重叠前向没装上时原路径会拒绝多请求波, 所以让启动失败(两个 rank 同时失败, 不会挂死)。
            if pp2_enabled:
                raise RuntimeError("H3_STAGE_OVERLAP 与 H3_DIT_PP2 不能同时开启")
            from scripts.diagnose import h3_stage_overlap

            h3_stage_overlap.install(pipeline, self.rank)
        if os.environ.get("H3_DEBUG_BLOCK_TIMING", "0") == "1":
            _install_block_timing(pipeline, self.rank)
        _install_activation_dump(pipeline, self.rank)
        if os.environ.get("H3_STAGE_TIMING", "0") == "1":
            _install_stage_timing(pipeline, self.rank)
        if os.environ.get("H3_SYNC_AUDIT", "0") == "1":
            try:
                from scripts.diagnose import h3_sync_audit

                h3_sync_audit.install(pipeline, self.rank)
            except Exception as error:  # 诊断开关: 失败只禁用审计, 不影响服务
                print(f"H3_SYNC_AUDIT rank={self.rank} DISABLED {type(error).__name__}: {error}", flush=True)
        from scripts.diagnose.sp218.sp218_bootstrap import install as install_sp218
        install_sp218(self.rank, pipeline, _install_sp176_release)
        return result

    def execute_model(self, *args, **kwargs):
        global _EXEC_COUNT
        _EXEC_COUNT += 1
        logged = _EXEC_COUNT <= 8 or _EXEC_COUNT % 50 == 0
        if logged:
            _mem_log("exec-begin")
        result = super().execute_model(*args, **kwargs)
        if inspect.isawaitable(result):
            async def _logged():
                try:
                    return await result
                finally:
                    if logged:
                        _mem_log("exec-end")
            return _logged()
        if logged:
            _mem_log("exec-end")
        return result
