"""Optional H3 TP2 BF16 NZ packing. Only call once during single-threaded load."""
import torch
import torch_npu

FORMAT = 29


def require(ok, msg):
    if not ok:
        raise RuntimeError("H3_DIT_NZ: " + msg)


@torch.no_grad()
def pack_one(weight):
    require(weight.dtype == torch.bfloat16 and weight.device.type == "npu"
            and weight.is_contiguous() and weight.storage_offset() == 0
            and weight.ndim == 2 and all(n % 16 == 0 for n in weight.shape)
            and not weight.requires_grad, "unexpected BF16 parameter")
    require(torch_npu.get_npu_format(weight) == 2, "requires ND storage")
    old = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    require(old in (b"enable", b"disable"), "unknown format setting")
    try:
        torch.npu.config.allow_internal_format = True
        nz = torch_npu.npu_format_cast(weight.detach(), FORMAT)
        require(torch_npu.get_npu_format(nz) == FORMAT, "NZ not available")
        require(torch.equal(weight, torch_npu.npu_format_cast(nz, 2)), "lossy round trip")
        # Retain the registered vLLM parameter object and its TP loader metadata.
        weight.data = nz
    finally:
        torch.npu.config.allow_internal_format = old == b"enable"
    require(torch_npu.get_npu_format(weight) == FORMAT and weight.is_contiguous(),
            "parameter did not retain NZ")
    require(torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == old, "restore failed")


def candidates(model):
    require(len(model.blocks) == 50, "expected 50 DiT blocks")
    owners = {}
    for _, w in model.named_parameters(remove_duplicate=False):
        key = w.untyped_storage().data_ptr()
        owners[key] = owners.get(key, 0) + 1
    seen = set()
    layers = []
    for b in model.blocks:
        for layer, shape in ((b.attn.qkv_proj, (10752, 5376)),
                             (b.mlp.fc1, (14336, 5376)),
                             (b.mlp.fc2, (5376, 7168)),
                             (b.attn.out_proj, (5376, 3584))):
            w = layer.weight
            key = w.untyped_storage().data_ptr()
            require(layer.tp_size == 2 and layer.bias is None and tuple(w.shape) == shape
                    and w.device == model.blocks[0].mlp.fc2.weight.device
                    and w.dtype == torch.bfloat16 and w.is_contiguous()
                    and w.storage_offset() == 0 and not w.requires_grad
                    and w.untyped_storage().nbytes() == w.numel()*w.element_size()
                    and torch_npu.get_npu_format(w) == 2
                    and key not in seen and owners.get(key) == 1, "unexpected weight or alias")
            seen.add(key)
            layers.append(layer)
    return layers


def install(pipeline, rank):
    import os
    import torch.distributed as dist
    from scripts.diagnose.h3_tp_overlap import _vote
    require(dist.get_world_size() == 2 and all(os.getenv(k) != "1"
            for k in ("H3_DIT_PP2", "H3_DIT_NPUGRAPH")), "requires eager TP2")
    device = pipeline.transformer.blocks[0].mlp.fc2.weight.device
    ok = False
    try:
        targets = candidates(pipeline.transformer)
        ok = torch.npu.mem_get_info(device)[0] > 2 * 2**30
    except (RuntimeError, ValueError, AttributeError) as exc:
        print(f"H3_DIT_NZ rank={rank} skipped {exc}", flush=True)
    if not _vote(ok, device):
        print(f"H3_DIT_NZ rank={rank} disabled", flush=True)
        return
    # Never serve after partial conversion. Fail both ranks and reload original ND.
    done = False
    try:
        for layer in targets:
            pack_one(layer.weight)
        torch.npu.synchronize(device)
        done = True
    finally:
        require(_vote(done, device), "incomplete packing, restart with H3_DIT_NZ=0")
    pipeline._h3_nz_ready = True
    print(f"H3_DIT_NZ rank={rank} packed={len(targets)}", flush=True)
