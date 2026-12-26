"""Optional startup selection. Write only beneath a fresh private directory."""
import ctypes, hashlib, importlib.util, json, os, shutil, sys, tempfile
from pathlib import Path

OBJ="LaserAttention_e5112a1f6036d948f85f69f52f575284.o"
LIB="ops/vendors/aie_ascendc"
KERNEL=Path(LIB)/"op_impl/ai_core/tbe/kernel/ascend910_93/laser_attention"/OBJ
NEW="56a993a78ad4b128c910b01b3989f65474d5bdb1b35d845d65a8767cdce03665"
OLD="e5d6ba57e41a934039d11620232696b24af4578d97709f9d8e078077f9e1c39c"
def verify(p,digest):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise ValueError("unexpected file "+p.name)

def select(src,package,tmp):
    verify(package/OBJ,NEW)
    verify(src/KERNEL,OLD)
    verify((src/KERNEL).with_suffix(".json"),"0eda68c071db6dfd070aca4ab664e42e4b3e3354730f3c608cbcd7b4f6b9e5ab")
    verify(src/"layers/_custom_ops.py","58988ad797b6ca5c85203e488918f0c5b45b91547b57ad7dc88669b9e4809714")
    verify(src/"env.py","504b86f4666d33fd4184737da22bc689ff92733263b84de9566a0b5c93b5097a")
    root=Path(tempfile.mkdtemp(dir=tmp,prefix="laser-"))
    try:
        clone=root/"mindiesd"
        shutil.copytree(src,clone,symlinks=True,ignore=shutil.ignore_patterns("__pycache__"))
        obj=clone/KERNEL
        md=obj.with_suffix(".json")
        lib=clone/LIB/"op_api/lib/libcust_opapi.so"
        for p in (obj,md,lib):
            if not p.resolve().is_relative_to(clone) or p.samefile(src/p.relative_to(clone)):
                raise ValueError("unsafe path")
        verify(lib,"6b8db3f25acc4138765b2d51ce5f0ffa0e5f98c0092ef490143d567f65f70383")
        handle=ctypes.CDLL(str(lib),mode=os.RTLD_LAZY|os.RTLD_LOCAL)
        for f in ("aclnnLaserAttention","aclnnLaserAttentionGetWorkspaceSize"):
            getattr(handle,f)
        meta=json.loads(md.read_text())
        if (meta["coreType"],meta["taskRation"],meta["opParaSize"],len(meta["parameters"]))!=("MIX","1:2",88,9):
            raise ValueError("unexpected kernel ABI")
        if meta["sha256"]!=OLD:
            raise ValueError("signature mismatch")
        shutil.copyfile(package/OBJ,obj)
        verify(obj,NEW)
        meta["sha256"]=NEW
        md.write_text(json.dumps(meta,indent=2))
        return root
    except Exception:
        shutil.rmtree(root)
        raise

if __name__=="__main__":
    src=Path(importlib.util.find_spec("mindiesd").origin).resolve().parent
    print(select(src,Path(sys.argv[1]),sys.argv[2]))
