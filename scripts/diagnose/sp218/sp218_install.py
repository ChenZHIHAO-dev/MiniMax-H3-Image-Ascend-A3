"""Install only after source/model agreement and existing NZ/overlap hooks."""
import types
import torch.distributed as dist
from vllm.distributed import get_tp_group
from sp218_ops import Ops
from sp218_guard import model_ok,request_ok
from sp218_body import block_forward
from sp218_dispatch import wrap

def install(rank,pipeline):
    transformer=pipeline.transformer
    assert not getattr(transformer,'_sp176_installed',False)
    group=get_tp_group().device_group
    assert dist.get_world_size(group)==2 and dist.get_rank(group)==rank
    ops=Ops(rank,group)
    try:accepted=model_ok(transformer,rank)
    except Exception:accepted=False
    assert ops.vote(accepted,transformer.blocks[0].norm1.weight.device),'SP218 model contract'
    state=types.SimpleNamespace(ops=ops,inside=False,active=False,allowed=False,
        rows=0,next_block=0,sequence=0)
    state.pending_gate = None
    for index,block in enumerate(transformer.blocks):
        original_block=block.forward
        original_out=block.attn.out_proj.forward
        def out_forward(layer,x,_original=original_out):
            return (ops.project(layer,x),None) if state.active else _original(x)
        def wrapped(block,x,_index=index,_original=original_block,**kw):
            if _index==0:
                assert state.inside
                state.rows=x.shape[0]
                device=transformer.blocks[0].norm1.weight.device
                try:local=state.allowed and x.device==device and request_ok(x,kw)
                except Exception:local=False
                state.active=ops.vote(local,device,x.shape[0])
            if not state.active:return _original(x,**kw)
            return block_forward(block,x,kw,state,_index)
        block.attn.out_proj.forward=types.MethodType(out_forward,block.attn.out_proj)
        block.forward=types.MethodType(wrapped,block)
    transformer.forward=types.MethodType(wrap(transformer,state),transformer)
    transformer._sp176_installed=True
    transformer._sp218_installed=True
    print(f'SP218 rank={rank} installed layers=50 rs=100 ag=1 agmm=100',flush=True)
