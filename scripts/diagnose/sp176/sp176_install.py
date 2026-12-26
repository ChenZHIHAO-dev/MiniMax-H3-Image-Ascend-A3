"""Development-only instance hooks. Install after existing NZ/overlap/norm hooks."""
import types
import torch.distributed as dist
from vllm.distributed import get_tp_group
from sp176_ops import Ops
from sp176_guard import model_ok, request_ok
from sp176_body import block_forward


def install(rank, pipeline):
    transformer = pipeline.transformer
    assert not getattr(transformer, '_sp176_installed', False)
    group = get_tp_group().device_group
    assert dist.get_world_size(group) == 2 and dist.get_rank(group) == rank
    ops = Ops(rank, group)
    try:
        accepted = model_ok(transformer, rank)
    except Exception as error:
        print(f'SP176 rank={rank} contract_error={type(error).__name__}', flush=True)
        accepted = False
    assert ops.vote(accepted, transformer.blocks[0].norm1.weight.device), 'SP176 model contract'
    state = types.SimpleNamespace(ops=ops, active=False, inside=False, allowed=False,
                                  rows=0, next_block=0, sequence=0)
    original_transformer = transformer.forward

    def forward(self, *args, **kwargs):
        assert not state.inside, 'SP176 concurrent/reentrant invocation unsupported'
        state.inside = True
        state.sequence += 1
        state.allowed = kwargs.get('control_rows') is None
        state.active = False
        state.next_block = 0
        before = ops.rs, ops.ag
        try:
            result = original_transformer(*args, **kwargs)
            assert not state.active or state.next_block == 50
            rs, ag = ops.rs - before[0], ops.ag - before[1]
            if state.active:
                assert (rs, ag) == (100, 101)
            else:
                assert (rs, ag) == (0, 0)
            print(f'SP176 rank={rank} seq={state.sequence} active={int(state.active)} rows={state.rows} '
                  f'blocks={state.next_block} rs={rs} ag={ag}', flush=True)
            return result
        finally:
            state.inside = state.active = state.allowed = False
            state.rows = state.next_block = 0

    for index, block in enumerate(transformer.blocks):
        original_block = block.forward
        original_out = block.attn.out_proj.forward

        def out_forward(layer, x, _original=original_out):
            return (ops.project(layer, x), None) if state.active else _original(x)

        def wrapped(block, x, _index=index, _original=original_block, **kw):
            if _index == 0:
                assert state.inside
                state.rows = x.shape[0]
                local = (state.allowed and x.device == transformer.blocks[0].norm1.weight.device
                         and request_ok(x, kw))
                state.active = ops.vote(local, x.device)
                if state.active:
                    state.rows = x.shape[0]
            if not state.active:
                return _original(x, **kw)
            return block_forward(block, x, kw, state, _index)

        block.attn.out_proj.forward = types.MethodType(out_forward, block.attn.out_proj)
        block.forward = types.MethodType(wrapped, block)
    transformer.forward = types.MethodType(forward, transformer)
    transformer._sp176_installed = True
    print(f'SP176 rank={rank} installed layers=50 final_residual_ag=1', flush=True)
