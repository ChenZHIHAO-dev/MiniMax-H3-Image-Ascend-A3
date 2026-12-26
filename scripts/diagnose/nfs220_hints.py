"""Read-only bounded sequential hints; no background readers or cache toggles."""
import json,os

def fs_kind(fd):
    with open('/proc/self/fdinfo/'+str(fd)) as f:
        mount=next(line.split()[1] for line in f if line.startswith('mnt_id:'))
    with open('/proc/self/mountinfo') as f:
        for line in f:
            left,_,right=line.partition(' - ')
            if left.split()[0]==mount:return right.split()[0]
    return 'unknown'

def read_at(fd,size,offset):
    if hasattr(os,'pread'):return os.pread(fd,size,offset)
    os.lseek(fd,offset,os.SEEK_SET)
    return os.read(fd,size)

class Hints:
    def __init__(self,fd,size,advice=None):
        self.fd,self.size=fd,size
        self.advice=advice or os.posix_fadvise
        self.bytes=self.ok=self.failed=0
        self.seen=set()
        self.offsets={}
        raw=read_at(fd,8,0)
        if len(raw)!=8:raise ValueError('short header length')
        length=int.from_bytes(raw,'little')
        if not 0<length<=8*2**20 or 8+length>size:raise ValueError('header bounds')
        raw=read_at(fd,length,8)
        if len(raw)!=length:raise ValueError('short header')
        for name,item in json.loads(raw).items():
            if name=='__metadata__':continue
            start,end=item['data_offsets']
            if not 0<=start<=end<=size-8-length:raise ValueError('tensor bounds')
            self.offsets[name]=(start+8+length,end+8+length)
    def before(self,name):
        if name in self.seen:return
        self.seen.add(name)
        start,end=self.offsets[name]
        target=min(end,start+64*2**20)
        while start<target:
            count=min(4*2**20,target-start)
            try:self.advice(self.fd,start,count,getattr(os,'POSIX_FADV_WILLNEED',3))
            except OSError:
                self.failed+=1
                raise
            start+=count
            self.bytes+=count
            self.ok+=1
