"""Retryable official weight acquisition; pwrite avoids a second 3 GB copy."""
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
import requests

root=Path(__file__).resolve().parents[1]
revision=json.loads((root/'artifacts/environment/model-api.json').read_text())['sha']
expected=json.loads((root/'artifacts/environment/weight-expected.json').read_text())
expected={k.lower():v for k,v in expected.items()}
size=int(expected['x-linked-size']); sha=expected['x-linked-etag'].strip('"')
target=root/'models/Qwen2.5-1.5B-Instruct/model.safetensors'
partial=target.with_suffix('.partial')
progress=root/'artifacts/environment/download-progress.json'
source=os.environ.get('SAGE_DOWNLOAD_SOURCE','huggingface')
url=(f'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/{revision}/model.safetensors'
     if source=='huggingface' else 'https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master/model.safetensors')
block=4*1024*1024
done=set(json.loads(progress.read_text()) if progress.exists() else [])
fd=os.open(str(partial),os.O_CREAT|os.O_RDWR,0o644)
os.ftruncate(fd,size)
started=time.time()

def fetch(start):
    end=min(start+block,size)-1
    for attempt in range(8):
        try:
            r=requests.get(url+f'?sage_range={start}',headers={'Range':f'bytes={start}-{end}'},timeout=(15,70))
            if r.status_code!=206 or r.headers.get('content-range','').split('/')[0]!=f'bytes {start}-{end}':
                raise RuntimeError(f'Range mismatch {r.status_code} {r.headers.get("content-range")}')
            if len(r.content)!=end-start+1: raise RuntimeError('Truncated range')
            written=os.pwrite(fd,r.content,start)
            if written!=len(r.content): raise RuntimeError('Short write')
            return start
        except Exception as e:
            print(json.dumps({'offset':start,'attempt':attempt,'error':str(e)[:180]}),flush=True)
            time.sleep(min(attempt+1,5))
    raise RuntimeError(f'Cannot download range {start}')

try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('SAGE_DOWNLOAD_WORKERS','32'))) as pool:
        futures=[pool.submit(fetch,s) for s in range(0,size,block) if s not in done]
        for f in concurrent.futures.as_completed(futures):
            done.add(f.result()); progress.write_text(json.dumps(sorted(done)))
            if len(done)%8==0: print(json.dumps({'parts':len(done),'total_parts':(size+block-1)//block,'seconds':round(time.time()-started,1)}),flush=True)
finally: os.close(fd)
h=hashlib.sha256()
with partial.open('rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
assert h.hexdigest()==sha, (h.hexdigest(),sha)
partial.rename(target)
manifest={'repository':'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct','revision':revision,
          'weight_download_source':url,'weight_expected_sha256':sha,'weight_verified':True,'files':{}}
for p in target.parent.iterdir():
    if p.is_file():
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        manifest['files'][p.name]={'bytes':p.stat().st_size,'sha256':h.hexdigest()}
(root/'artifacts/environment/model-manifest.json').write_text(json.dumps(manifest,indent=2))
print('Official weight SHA256 verified: '+sha,flush=True)
