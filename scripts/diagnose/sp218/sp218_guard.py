"""Admit both ranks before new collectives; unsupported requests use the engine."""
import torch,torch_npu
from sp176_guard import model_ok as original_model_ok,request_ok as original_request_ok
from vllm.model_executor.layers.linear import QKVParallelLinear,MergedColumnParallelLinear,UnquantizedLinearMethod

def column_ok(layer,rank,columns,cls,device):
    return (type(layer) is cls and type(layer.quant_method) is UnquantizedLinearMethod
        and layer.tp_size==2 and layer.tp_rank==rank and not layer.gather_output
        and not layer.skip_bias_add and layer.return_bias and layer.bias is None
        and tuple(layer.weight.shape)==(columns,5376)
        and layer.weight.dtype==torch.bfloat16 and layer.weight.device==device
        and not layer.weight.requires_grad
        and torch_npu.get_npu_format(layer.weight)==torch_npu.get_npu_format(layer.weight.t())==29
        and not layer._forward_hooks and not layer._forward_pre_hooks
        and getattr(layer,'_compiled_call_impl',None) is None)

def model_ok(transformer,rank):
    if not original_model_ok(transformer,rank):return False
    for block in transformer.blocks:
        if block.attn._forward_pre_hooks or getattr(block.attn,'_compiled_call_impl',None) is not None:return False
        device=block.norm1.weight.device
        if not column_ok(block.attn.qkv_proj,rank,10752,QKVParallelLinear,device):return False
        if not column_ok(block.mlp.fc1,rank,14336,MergedColumnParallelLinear,device):return False
    return True

def request_ok(x,kw):
    if not original_request_ok(x,kw):return False
    return True
