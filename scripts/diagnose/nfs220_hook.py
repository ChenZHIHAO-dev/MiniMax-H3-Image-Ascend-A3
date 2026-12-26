"""Install before super().load_model; only replace the loader's local reference."""
import functools,os
from pathlib import Path
from .nfs220 import _consume
from .nfs220_hints import fs_kind
from .nfs220_sync import ACTIVE,Agreement,synchronize_device

def install():
    if os.getenv('H3_NFS220')!='1':return False
    if os.getenv('H3_NFS220_READY')!='1':raise RuntimeError('NFS220 requires the shared parent probe')
    from vllm_omni.diffusion.model_loader import diffusers_loader as module
    original=module.safetensors_weights_iterator
    if getattr(original,'_nfs220',False):return True
    key=original.__globals__['_natural_sort_key']
    @functools.wraps(original)
    def iterator(hf_weights_files,use_tqdm_on_load,safetensors_load_strategy=None,*args,**kwargs):
        files,tqdm,strategy=hf_weights_files,use_tqdm_on_load,safetensors_load_strategy
        ordered=sorted(files,key=key)
        parents={Path(f).parent.name for f in ordered}
        if len(parents)!=1 or next(iter(parents)) not in ('transformer','text_encoder'):
            yield from original(files,tqdm,strategy,*args,**kwargs)
            return
        if not ACTIVE.acquire(blocking=False):raise RuntimeError('NFS220 concurrent iterator rejected')
        try:
            agreement=Agreement()
            print('NFS220 group='+next(iter(parents))+' rank='+str(agreement.rank)+' shards='+str(len(ordered))+' strategy='+str(strategy),flush=True)
            agreement.check('api',[strategy,len(ordered),bool(args),sorted(kwargs)])
            expected={'transformer':12,'text_encoder':14}[next(iter(parents))]
            if len(ordered)!=expected:raise RuntimeError('NFS220 unexpected shard count')
            if args or kwargs or strategy not in (None,'lazy'):
                yield from original(files,tqdm,strategy,*args,**kwargs)
                return
            yield from _consume(ordered,lambda paths:original(paths,tqdm,'lazy'),agreement,
                sync=synchronize_device,filesystem=fs_kind,advice=None)
        finally:ACTIVE.release()
    iterator._nfs220=True
    module.safetensors_weights_iterator=iterator
    return True
