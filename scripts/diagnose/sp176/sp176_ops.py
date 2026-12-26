"""Native TP2 communication; no state survives a transformer invocation."""
import torch
import torch_npu
import torch.distributed as dist

class Ops:
    def __init__(self, rank, group):
        self.rank, self.group = rank, group
        self.rs = self.ag = 0
        self.hcom = group._get_backend(torch.device('npu')).get_hccl_comm_name(rank)

    def gather(self, shard):
        full = torch.empty((shard.shape[0] * 2, shard.shape[1]), dtype=shard.dtype, device=shard.device)
        dist.all_gather_into_tensor(full, shard.contiguous(), group=self.group)
        self.ag += 1
        return full

    def project(self, layer, x):
        assert x.shape[1] == layer.weight.shape[1] and x.shape[0] % 2 == 0
        out = torch_npu.npu_mm_reduce_scatter_base(
            x, layer.weight.t(), self.hcom, 2, reduce_op='sum', comm_turn=0, comm_mode='aiv')
        assert out.shape == (x.shape[0] // 2, 5376) and out.dtype == torch.bfloat16
        self.rs += 1
        return out

    def vote(self, accepted, device):
        value = torch.tensor([int(not accepted)], dtype=torch.int32, device=device)
        dist.all_reduce(value, group=self.group)
        return value.item() == 0
