"""Experimental token-row split for dense H3 TP2 columns. No K reduction split."""
import functools
import torch

FIRST = 12288
ROWS = tuple(range(16384, 16641, 16))

@functools.lru_cache(maxsize=8)
def _hardware(device):
    p = torch.npu.get_device_properties(device)
    return p.name, (p.cube_core_num, p.vector_core_num)


def _effective_cores():
    # A stream may be capped below the physical chip. Never infer a larger device.
    physical = active = None
    errors = (AttributeError, RuntimeError, KeyError, TypeError, ValueError)
    try:
        name, physical = _hardware(torch.npu.current_device())
    except errors:
        try:
            name = torch.npu.get_device_name()
        except errors:
            name = "unknown"
    expected = {"Ascend910_9362": (20, 40), "Ascend910_9382": (24, 48)}.get(name)
    if physical is None:
        physical = expected
    try:
        lim = torch.npu.get_stream_limit(torch.npu.current_stream())
        active = (lim["cube_core_num"], lim["vector_core_num"])
    except errors:
        pass
    if expected and physical != expected:
        return name, physical, active, None
    if active is None:
        return name, physical, active, physical
    if physical is None:
        return name, physical, active, active
    if active not in ((20, 40), (24, 48)) or physical not in ((20, 40), (24, 48)):
        return name, physical, active, None
    return name, physical, active, min(physical, active)


def choose_rows(name, packed):
    if not packed:
        return FIRST
    cores = _effective_cores()[-1]
    if cores == (24, 48):
        return {"qkv": 11520, "fc1": 11776}.get(name, FIRST)
    # Unrecognized hardware: use the unsplit, still bitwise-probed column plan.
    return 0


def split_mm(x, weight, first):
    y = x.new_empty((x.shape[0], weight.shape[0]))
    wt = weight.t()
    if first == 0:
        torch.mm(x,wt,out=y)
        return y
    torch.mm(x[:first], wt, out=y[:first])
    torch.mm(x[first:], wt, out=y[first:])
    return y

def supported(layer, width, kind, methods, device_type="npu"):
    return (type(layer) in kind and type(layer.quant_method) in methods
            and layer.tp_size == 2 and layer.bias is None
            and not layer.gather_output and layer.return_bias
            and getattr(layer,"custom_op",None) is None
            and "forward" not in vars(layer)
            and layer.weight.device.type == device_type
            and layer.weight.dtype == torch.bfloat16
            and tuple(layer.weight.shape) == (width,5376)
            and layer.weight.is_contiguous())

def bind(layer, allowed, name, calls, rank, first=FIRST, packed=False):
    original = layer.forward
    @functools.wraps(original)
    def forward(input_):
        x = input_
        if (x.ndim != 2 or x.size(0) not in allowed or x.size(1) != layer.weight.size(1)
                or not x.is_contiguous() or torch.is_grad_enabled()
                or x.dtype != layer.weight.dtype or x.device != layer.weight.device):
            return original(input_)
        if calls[name] < 0:
            return original(input_)
        if packed and calls[name] % 50 == 0:
            live = choose_rows(name, True)
            if live != first:
                print(f"COL116 rank={rank} {name} plan mismatch install={first} live={live}; engine", flush=True)
                calls[name] = -1
                return original(input_)
            if calls[name] == 0:
                print(f"COL116 rank={rank} {name} verified live={live}", flush=True)
        result = split_mm(x,layer.weight,first)
        calls[name] += 1
        if calls[name] % 300 == 0:
            print(f'COL116 rank={rank} name={name} calls={calls[name]} rows={x.size(0)}',flush=True)
        return result,None
    layer.forward = forward

@torch.inference_mode()
def install(pipeline,rank):
    import os
    import torch.distributed as dist
    if (not dist.is_initialized() or dist.get_world_size()!=2
            or os.environ.get("H3_DIT_NPUGRAPH")=="1"
            or os.environ.get("H3_DIT_PP2")=="1"):
        return
    from vllm.model_executor.layers import linear as v
    from vllm_ascend.ops import linear as a
    from scripts.diagnose.h3_tp_overlap import _vote
    methods=(a.AscendUnquantizedLinearMethod,v.UnquantizedLinearMethod)
    blocks=pipeline.transformer.blocks
    device=blocks[0].mlp.fc1.weight.device
    groups=[
        ('qkv',[b.attn.qkv_proj for b in blocks],10752,(v.QKVParallelLinear,a.AscendQKVParallelLinear)),
        ('fc1',[b.mlp.fc1 for b in blocks],14336,(v.MergedColumnParallelLinear,a.AscendMergedColumnParallelLinear)),
    ]
    calls={'qkv':0,'fc1':0}
    gen=torch.Generator(device='cpu').manual_seed(116)
    print(f"H3_HW rank={rank} name,physical,stream,effective={_effective_cores()}", flush=True)
    for name,layers,width,kind in groups:
        try:
            valid=len(layers)==50 and all(supported(l,width,kind,methods) for l in layers)
        except (AttributeError,TypeError,ValueError):
            valid=False
        if not _vote(valid,device):
            print("COL116 SKIP",rank,name,flush=True)
            continue
        packed = os.getenv("H3_NZ_SCHEDULE")=="1" and getattr(pipeline,"_h3_nz_ready",False)
        first = choose_rows(name,packed)
        allowed=set()
        base=None
        try:
            base=torch.randn((ROWS[-1],5376),generator=gen).to(torch.bfloat16).to(device)
            for m in ROWS:
                x=base[:m]
                ref,bias=layers[0](x)
                y=split_mm(x,layers[0].weight,first)
                if bias is None and torch.equal(ref,y):
                    allowed.add(m)
                del ref,y,x
            torch.npu.synchronize(device)
        except (ValueError, TypeError, RuntimeError) as exc:
            print("COL116 probe",rank,name,type(exc).__name__,str(exc)[:200],flush=True)
            allowed.clear()
        finally:
            del base
        if not _vote(len(allowed)==len(ROWS),device):
            print("COL116 SKIP",rank,name,"probe",flush=True)
            continue
        for layer in layers:
            bind(layer,frozenset(allowed),name,calls,rank,first,packed)
        print(f'COL116 rank={rank} {name} first={first} accepted={len(allowed)} rejected={sorted(set(ROWS)-allowed)}',flush=True)
