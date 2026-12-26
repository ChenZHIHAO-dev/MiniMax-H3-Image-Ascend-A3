"""Timed CPU-group metadata agreement, never a new device collective."""
import hashlib,json,os,threading
from datetime import timedelta
ACTIVE=threading.Lock()

class Agreement:
    def __init__(self):
        import torch,torch.distributed as dist
        from vllm.distributed import get_tp_group
        tp=get_tp_group()
        self.torch,self.dist,self.group=torch,dist,tp.cpu_group
        self.rank=tp.rank_in_group
        assert tp.world_size==2 and self.rank in (0,1)
        assert str(dist.get_backend(self.group)).lower()=='gloo'
        self.timeout=timedelta(seconds=min(3600,max(300,int(os.getenv('H3_NFS220_WAIT','600')))))
    def check(self,stage,payload):
        raw=hashlib.sha256(json.dumps([stage,payload],sort_keys=True).encode()).digest()
        value=self.torch.tensor(list(raw),dtype=self.torch.uint8,device='cpu')
        copies=[self.torch.empty_like(value) for _ in range(2)]
        work=self.dist.all_gather(copies,value,group=self.group,async_op=True)
        completed=work.wait(timeout=self.timeout)
        if not completed:raise TimeoutError('NFS220 CPU agreement timed out')
        if not self.torch.equal(copies[0],copies[1]):
            raise RuntimeError('NFS220 rank metadata/order mismatch at '+stage)

def synchronize_device():
    import torch
    torch.npu.synchronize(torch.npu.current_device())
