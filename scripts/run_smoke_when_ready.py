"""Wait for verified model acquisition, then run smoke only (full is a separate step)."""
import json
import subprocess
import time
from pathlib import Path

root=Path(__file__).resolve().parents[1]
manifest=root/'artifacts/environment/model-manifest.json'
for _ in range(720):
    if manifest.exists(): break
    time.sleep(10)
else: raise TimeoutError('Verified model manifest did not appear within two hours')
data=json.loads(manifest.read_text())
assert data.get('weight_verified'), 'Hash verification required'
for command in [
    ['bash','scripts/python.sh','-m','sage_defi.inference','--phase','smoke'],
    ['bash','scripts/python.sh','-m','sage_defi.evaluate','--phase','smoke']]:
    subprocess.run(command,cwd=root,check=True)
