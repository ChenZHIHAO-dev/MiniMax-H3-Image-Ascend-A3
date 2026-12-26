"""Experimental preinstall agreement. Any post-mutation error propagates."""
import os,sys,hashlib,importlib
from pathlib import Path
import torch
import torch.distributed as dist
from vllm.distributed import get_tp_group

NEW={'sp218_body.py': '0a1ddc00bac6f09c7e4fbf97e89a3542bccbf6588f1b76759d873fde704c181f', 'sp218_dispatch.py': 'b3370809250a5ae7cc70713b4959a0abca1ab33e86e11b92738a9941a4b491b4', 'sp218_guard.py': '66337c559764ec868d9a6ff643332b8ed03ea216da4fdff9272a0c8b38e3912d', 'sp218_install.py': 'f7fb29af5b80d8baf47157ddcae763b6054f23b7e62d1c9809cb489906d1a945', 'sp218_ops.py': 'ed68b8f9917a0c5ab5cab01b5b99a613f6f2c33900f0ce2f061907cabf2c16e4', 'sp218_qkv.py': 'fe753dd1c088195ca93738b58b2ccdc93e617957fbc110b395b18625dfb86e33', 'sp221_policy.py': '6c7a6d670eac5b663fccf589e67d90108da2b9d3f4e0c8d70d7f252e43c588cc'}
OLD={'sp176_body.py': '284a32a848dec63944ae5eecba7c41b9d26daf819ce2317374abc2f6efb6348b', 'sp176_guard.py': 'c9611610dcb95cac0a29559c1fb7d65a0b1c70fd307cd8d3494892b4020acdb2', 'sp176_install.py': '32d3013162cb60df339a44fb9d9b5007a31dcd36528e6624fc7e44f4ee3dcf1b', 'sp176_ops.py': 'af4f254d8e6b414da4110522ada724b5b0dde48076c2020aafb318402f214a3c'}

def install(rank,pipeline,fallback):
    base=Path(__file__).resolve().parent
    original=base.parent/'sp176'
    group=get_tp_group().device_group
    device=pipeline.transformer.blocks[0].norm1.weight.device
    accepted=False
    cube=vector=0
    try:
        assert os.environ.get('H3_SP176','1')=='1'
        for root,files in ((base,NEW),(original,OLD)):
            for name,digest in files.items():
                file=root/name
                assert file.resolve().parent==root and hashlib.sha256(file.read_bytes()).hexdigest()==digest
        sys.path.insert(0,str(base))
        from sp221_policy import decision
        assert Path(sys.modules['sp221_policy'].__file__).resolve()==base/'sp221_policy.py'
        props=torch.npu.get_device_properties(device)
        cube=int(getattr(props,'cube_core_num',0))
        vector=int(getattr(props,'vector_core_num',0))
        assert decision(os.environ.get('H3_AGMM218','auto'),cube,vector)
        sys.path.insert(0,str(original));sys.path.insert(0,str(base))
        guard=importlib.import_module('sp218_guard')
        installer=importlib.import_module('sp218_install')
        for name in tuple(n for n in NEW if n!='sp221_policy.py')+('sp176_guard.py','sp176_ops.py'):
            module=sys.modules[name[:-3]]
            root=base if name in NEW else original
            assert Path(module.__file__).resolve()==root/name
        accepted=guard.model_ok(pipeline.transformer,rank)
    except Exception as error:
        print(f'SP218 rank={rank} preinstall={type(error).__name__}',flush=True)
    vote=torch.tensor([int(not accepted),cube if rank==0 else -cube,vector if rank==0 else -vector],device=device,dtype=torch.int32)
    dist.all_reduce(vote,group=group)
    if any(vote.cpu().tolist()):
        print(f'SP218 rank={rank} fallback_sp176=1',flush=True)
        return fallback(pipeline,rank)
    installer.install(rank,pipeline)
