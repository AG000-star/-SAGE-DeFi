"""One-time official pinned model acquisition; experiments remain offline."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '0'
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
from huggingface_hub import snapshot_download, get_hf_file_metadata, hf_hub_url

root = Path(__file__).resolve().parents[1]
info = json.loads((root/'artifacts/environment/model-api.json').read_text())
revision = info['sha']
started = time.time()
target = snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', revision=revision,
    local_dir=str(root/'models/Qwen2.5-1.5B-Instruct'), max_workers=2,
    allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json', 'LICENSE', 'README.md'])
files = {}
for p in Path(target).iterdir():
    if p.is_file():
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
        files[p.name] = {'bytes': p.stat().st_size, 'sha256': h.hexdigest()}
weight_url = hf_hub_url('Qwen/Qwen2.5-1.5B-Instruct','model.safetensors',revision=revision)
expected = get_hf_file_metadata(weight_url).etag.strip('"')
assert files['model.safetensors']['sha256'] == expected, 'Official weight checksum mismatch'
(root/'artifacts/environment/model-manifest.json').write_text(json.dumps({
    'repository': 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct',
    'weight_download_source':weight_url,'weight_expected_sha256':expected,'weight_verified':True,
    'revision': revision, 'files': files, 'download_seconds': time.time()-started}, indent=2))
print(json.dumps({'revision': revision, 'files': list(files), 'seconds':time.time()-started}), flush=True)
