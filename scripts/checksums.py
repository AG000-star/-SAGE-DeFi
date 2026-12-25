import hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
paths=[]
for directory in ['sage_defi','scripts','configs','data','artifacts','figures','reports','tests']:
    paths.extend((root/directory).rglob('*'))
paths.extend([root/'README.md',root/'PROTOCOL.md'])
with (root/'artifacts/checksums.sha256').open('w') as f:
    for path in sorted(paths):
        if not path.is_file() or path.name=='checksums.sha256' or '__pycache__' in path.parts:continue
        h=hashlib.sha256()
        with path.open('rb') as src:
            for b in iter(lambda:src.read(8*1024*1024),b''):h.update(b)
        f.write(h.hexdigest()+'  '+str(path.relative_to(root))+'\n')
print('Checksums saved (model weight hash is in environment/model-manifest.json).')
