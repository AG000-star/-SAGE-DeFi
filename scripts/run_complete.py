"""Run the authorized full experiment after the inspected smoke gate passed."""
import json
import subprocess
import time
from pathlib import Path

root=Path(__file__).resolve().parents[1]
assert json.loads((root/'artifacts/smoke/gate.json').read_text())['passed']
steps=[
    ('full_inference',['-m','sage_defi.inference','--phase','full']),
    ('full_evaluation',['-m','sage_defi.evaluate','--phase','full']),
    ('exploratory',['-m','sage_defi.descriptive']),
    ('figures',['-m','sage_defi.plots']),
    ('final_audit',['-m','sage_defi.audit']),
    ('report',['-m','sage_defi.report']),
]
for name,arguments in steps:
    print(json.dumps({'stage':name,'event':'start','time':time.time()}),flush=True)
    log=root/'artifacts/logs'/f'{name}.log'
    with log.open('w') as f:
        subprocess.run(['bash','scripts/python.sh']+arguments,cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(json.dumps({'stage':name,'event':'complete','time':time.time()}),flush=True)
print('Full pipeline complete; visual inspection and checksums remain.',flush=True)
