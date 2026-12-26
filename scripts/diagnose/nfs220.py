"""Opt-in file coordination, preserving all original weight values."""
import os,stat,time
from pathlib import Path
from .nfs220_sync import ACTIVE,synchronize_device
from .nfs220_hints import Hints,fs_kind

def consume(files,reader,agreement,*,sync=synchronize_device,filesystem=fs_kind,advice=None):
    if not ACTIVE.acquire(blocking=False):raise RuntimeError('NFS220 concurrent iterator rejected')
    try:yield from _consume(files,reader,agreement,sync=sync,filesystem=filesystem,advice=advice)
    finally:ACTIVE.release()

def _consume(files,reader,agreement,*,sync,filesystem,advice):
    paths=[str(Path(path).resolve()) for path in files]
    identities=[]
    eligible=True
    for path in paths:
        try:
            with open(path,'rb') as f:
                st=os.fstat(f.fileno());kind=filesystem(f.fileno())
                eligible &= stat.S_ISREG(st.st_mode) and kind in ('nfs','nfs4')
                identities.append([path,st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns])
        except (OSError,ValueError,StopIteration) as error:
            eligible=False
            identities.append([path,'probe_error',type(error).__name__])
    agreement.check('plan',[identities,eligible])
    if not eligible:
        yield from reader(paths)
        return
    for path,identity in zip(paths,identities):
        started=time.monotonic()
        agreement.check('begin',identity)
        with open(path,'rb') as source:
            fd=source.fileno();hints=None;record=None;hint_init_fail=drop_ok=drop_fail=0
            if agreement.rank==0:
                try:hints=record=Hints(fd,identity[3],advice)
                except (OSError,ValueError,KeyError,TypeError):hint_init_fail=1
            for name,tensor in reader([path]):
                if hints is not None:
                    try:hints.before(name)
                    except (OSError,ValueError,KeyError):hints=None
                yield name,tensor
                del tensor
            sync()
            agreement.check('complete',identity)
            if agreement.rank==0 and os.getenv('H3_NFS220_DROP','1')=='1':
                current=os.fstat(fd)
                if [current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns]!=identity[1:]:
                    raise RuntimeError('NFS220 shard changed before drop')
                try:
                    (advice or os.posix_fadvise)(fd,0,identity[3],getattr(os,'POSIX_FADV_DONTNEED',4))
                    drop_ok=1
                except OSError:drop_fail=1
        print('NFS220 rank='+str(agreement.rank)+' shards='+str(len(paths))+' shard_done=1 seconds='+str(time.monotonic()-started)+
            ' hint_bytes='+str(record.bytes if record else 0)+' hint_ok='+str(record.ok if record else 0)+
            ' hint_fail='+str(hint_init_fail+(record.failed if record else 0))+' drop_ok='+str(drop_ok)+' drop_fail='+str(drop_fail),flush=True)
