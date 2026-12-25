import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
roots=['PROTOCOL.md','README.md','requirements.txt','configs','data','artifacts','figures','models','reports','scripts','sage_defi','tests','phase2']
records=[]
for entry in roots:
 p=ROOT/entry
 items=[p] if p.is_file() else sorted(x for x in p.rglob('*') if x.is_file())
 for f in items:
  h=hashlib.sha256()
  with f.open('rb') as stream:
   for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
  records.append({'path':str(f.relative_to(ROOT)),'size_bytes':f.stat().st_size,'sha256':h.hexdigest()})
out={'scope':'Phase1 root artifacts + complete Phase2 tree; captured after Phase3, read-only comparison snapshot','files':len(records),'total_bytes':sum(x['size_bytes'] for x in records),'entries':records}
(ROOT/'phase3/source_integrity_phase1_phase2.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='entries'},indent=2))
