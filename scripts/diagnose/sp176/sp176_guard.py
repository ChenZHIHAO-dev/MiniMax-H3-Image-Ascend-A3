"""Fail closed before the first new collective; unsupported requests use the engine."""
import os
import torch
import torch_npu
from vllm.model_executor.layers.linear import RowParallelLinear, UnquantizedLinearMethod

ROWS = tuple(range(16384, 16641, 16))

def layer_ok(layer, rank, k):
    return (type(layer) is RowParallelLinear and type(layer.quant_method) is UnquantizedLinearMethod
            and layer.tp_size == 2 and layer.tp_rank == rank and layer.reduce_results
            and layer.input_is_parallel and not layer.skip_bias_add and layer.bias is None
            and tuple(layer.weight.shape) == (5376, k)
            and layer.weight.dtype == torch.bfloat16
            and torch_npu.get_npu_format(layer.weight) == 29
            and torch_npu.get_npu_format(layer.weight.t()) == 29
            and not layer._forward_hooks and not layer._forward_pre_hooks)

def model_ok(transformer, rank):
    if any(os.environ.get(name, '0') == '1' for name in
           ('H3_DEBUG_BLOCK_TIMING', 'H3_DEBUG_ACT_DUMP', 'H3_SYNC_AUDIT',
            'H3_DIT_NPUGRAPH', 'H3_CROSS_GATE', 'H3_STAGE_OVERLAP', 'H3_DIT_PP2')):
        return False
    pc = transformer.parallel_config
    if getattr(pc, 'ulysses_degree', 1) != 1 or getattr(pc, 'ring_degree', 1) != 1:
        return False
    if len(transformer.blocks) != 50:
        return False
    for block in transformer.blocks:
        if block.attn.vdn is not None or block.attn.to_gate_compress is not None or block.attn.num_heads != 28 or block.attn.head_dim != 128:
            return False
        if not layer_ok(block.attn.out_proj, rank, 3584) or not layer_ok(block.mlp.fc2, rank, 7168):
            return False
        if any(tuple(n.weight.shape) != (5376,) or n.variance_epsilon != 1e-5
               for n in (block.norm1, block.norm2)):
            return False
    return True

def request_ok(x, kw):
    return (x.ndim == 2 and x.shape[0] in ROWS and x.shape[1] == 5376
            and x.dtype == torch.bfloat16 and x.stride(1) == 1
            and kw['packed_total'] == x.shape[0]
            and kw['combined_indices'].shape == (x.shape[0],)
            and kw['combined_indices'].dtype == torch.int64
            and kw['combined_indices'].device == x.device
            and kw['combined_indices'].stride(0) > 0
            and kw.get('num_requests', 1) == 1 and kw.get('sp_seq_lens') is None
            and kw.get('reference_kv_state') is None and not kw.get('reference_kv_compact', False)
            and kw.get('vdn_window') is None)
