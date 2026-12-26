"""Native complete-K operations; counters describe actual API submissions."""
import torch,torch_npu
import torch.distributed as dist
from sp176_ops import Ops as Original

class Ops(Original):
    def __init__(self,rank,group):
        super().__init__(rank,group)
        self.agmm=self.qkv=self.fc1=0
    def vote(self,accepted,device,rows=0):
        value=torch.tensor([int(not accepted),rows if self.rank==0 else -rows],dtype=torch.int32,device=device)
        dist.all_reduce(value,group=self.group)
        rejected,difference=value.cpu().tolist()
        return rejected==0 and difference==0
    def gather_mm(self,layer,shard,kind):
        assert kind in ('qkv','fc1') and shard.shape[1]==5376 and shard.is_contiguous()
        columns=10752 if kind=='qkv' else 14336
        out,full=torch_npu.npu_all_gather_base_mm(shard,layer.weight.t(),self.hcom,2,
            bias=None,gather_index=0,gather_output=True,comm_turn=0,comm_mode='aiv')
        rows=shard.shape[0]*2
        assert out.shape==(rows,columns) and full.shape==(rows,5376)
        assert out.dtype==full.dtype==torch.bfloat16 and out.device==full.device==shard.device
        assert out.is_contiguous() and full.is_contiguous()
        self.agmm+=1
        if kind=='qkv':self.qkv+=1
        else:self.fc1+=1
        return out,full
