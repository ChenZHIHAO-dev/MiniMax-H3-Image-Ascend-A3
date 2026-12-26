"""Single-parent metadata probe; its common decision is inherited by all workers."""
import ast,sys
from pathlib import Path
from nfs220_hints import fs_kind

def probe(root):
    for name in ('nfs220.py','nfs220_hook.py','nfs220_hints.py','nfs220_sync.py'):
        ast.parse(Path(__file__).with_name(name).read_text(encoding='utf-8'))
    expected={'transformer':12,'text_encoder':14}
    kinds=set()
    for component,count in expected.items():
        files=sorted((Path(root)/component).glob('*.safetensors'))
        if len(files)!=count:return False
        for path in files:
            with path.open('rb') as file:kinds.add(fs_kind(file.fileno()))
    return kinds<={'nfs','nfs4'}
if __name__=='__main__':
    print('1' if probe(sys.argv[1]) else '0')
