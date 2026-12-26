"""Full attention and FC1, row-sharded residual; only the last block restores full rows."""
from vllm_omni.diffusion.layers import indexed_modulation as native
from scripts.diagnose import h3_norm_opt as norm
from sp218_qkv import projected


def block_forward(block, x, kw, state, index):
    ops = state.ops
    m = state.rows
    half = m // 2
    ids = kw['combined_indices'][ops.rank * half:(ops.rank + 1) * half]
    if index == 0:
        x = x[ops.rank * half:(ops.rank + 1) * half]
    assert x.shape == (half, 5376) and index == state.next_block
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = block.adaln_proj(kw['t_emb'])
    pending = getattr(state, 'pending_gate', None)
    if index == 0:
        assert pending is None
        h, reason = norm._fast_rms(x, block.norm1.weight, shift_a, scale_a, ids,
                                   block.norm1.variance_epsilon)
        assert h is not None, reason
    else:
        assert pending is not None and pending[2] == index
        gate, branch, _ = pending
        x, h = native.indexed_gate_rms_norm_scale_shift(
            x, gate, branch, block.norm1.weight, shift_a, scale_a, ids,
            block.norm1.variance_epsilon)
        state.pending_gate = None
    raw,full = ops.gather_mm(block.attn.qkv_proj,h,'qkv')
    attention_kw = {k: v for k, v in kw.items() if k not in ('t_emb', 'combined_indices')}
    attention_kw['reference_kv_layer_index'] = block.layer_index
    with projected(block.attn.qkv_proj,full,raw):
        h = block.attn(full, **attention_kw)
    del raw,full
    x, h = native.indexed_gate_rms_norm_scale_shift(
        x, gate_a, h, block.norm2.weight, shift_m, scale_m, ids,
        block.norm2.variance_epsilon)
    raw,full = ops.gather_mm(block.mlp.fc1,h,'fc1')
    h = block.mlp.act_fn(raw)
    del raw,full
    h = ops.project(block.mlp.fc2, h)
    if index == 49:
        x = native.indexed_gate(x, gate_m, h, ids)
    else:
        state.pending_gate = (gate_m, h, index + 1)
    state.next_block += 1
    return ops.gather(x) if index == 49 else x
