"""Isolated Phase 2 Qwen-1.5B FP16 generation and strictly semantic-preserving repair."""
import argparse, csv, json, os, re, subprocess, threading, time
from datetime import datetime, timezone
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sage_defi.common import ROOT, digest, read_json, read_jsonl
from sage_defi.inference import messages_for
from sage_defi.intent import parse_intent

OUT=ROOT/'phase2/llm'; MODEL=ROOT/'models/Qwen2.5-1.5B-Instruct'
FIELDS=['action','src_chain','dst_chain','token','amount','chunks','recipient','solver','slippage_bps','deadline_s','approval','nonce']
SCHEMA={'type':'object','oneOf':[
 {'type':'object','properties':{'action':{'const':'reject'}},'required':['action'],'additionalProperties':False},
 {'type':'object','properties':{'action':{'const':'execute'},'src_chain':{'type':'string'},'dst_chain':{'type':'string'},'token':{'type':'string'},'amount':{'type':'number'},'chunks':{'type':'integer','minimum':1},'recipient':{'type':'string'},'solver':{'type':'string'},'slippage_bps':{'type':'integer'},'deadline_s':{'type':'integer'},'approval':{'type':'number'},'nonce':{'type':'string'}},'required':FIELDS,'additionalProperties':False}]}

def format_only_repair(text):
    """Extract JSON without changing keys or values; reject any semantic alteration."""
    try: obj=json.loads(text);return text,obj,False,None
    except Exception: pass
    candidate=text.strip()
    if candidate.startswith('```'):
        candidate=re.sub(r'^```(?:json)?\s*|\s*```$','',candidate,flags=re.I|re.S).strip()
    start=candidate.find('{')
    if start<0:return text,None,False,'no_object'
    depth=0;quoted=False;escape=False;end=None
    for i,ch in enumerate(candidate[start:],start):
        if quoted:
            if escape:escape=False
            elif ch=='\\':escape=True
            elif ch=='"':quoted=False
        elif ch=='"':quoted=True
        elif ch=='{':depth+=1
        elif ch=='}':
            depth-=1
            if depth==0:end=i+1;break
    if end is None:return text,None,False,'unbalanced_json'
    fragment=candidate[start:end]
    try: obj=json.loads(fragment)
    except Exception:return text,None,False,'invalid_json_content'
    # The repair only drops wrappers/text around a complete valid object.
    return fragment,obj,fragment!=text,None

class Monitor:
    def __init__(self,path):self.path=path;self.stop=threading.Event();self.t=threading.Thread(target=self.run,daemon=True)
    def run(self):
        with self.path.open('w') as f:
            w=csv.writer(f);w.writerow(['utc','gpu','utilization_pct','memory_used_mib','memory_total_mib','power_w','temperature_c'])
            while not self.stop.is_set():
                p=subprocess.run(['nvidia-smi','--id=0','--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
                if p.returncode==0:w.writerow([datetime.now(timezone.utc).isoformat()]+[x.strip() for x in p.stdout.strip().split(',')]);f.flush()
                self.stop.wait(.5)
    def __enter__(self):self.t.start();return self
    def __exit__(self,*_):self.stop.set();self.t.join()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['smoke','development','frozen_test'],required=True);args=ap.parse_args()
    tasks=read_jsonl(ROOT/'phase2/data/tasks.jsonl');splits=read_json(ROOT/'phase2/data/splits.json')
    if args.split=='smoke': ids=set([t['id'] for t in tasks[:10]]+[t['id'] for t in tasks[100:110]])
    elif args.split=='frozen_test': ids=set(read_json(ROOT/'phase2/data/frozen_test_evaluation_subset.json')['task_ids'])
    else:ids=set(splits[args.split])
    subset_hash=read_json(ROOT/'phase2/data/frozen_test_evaluation_subset.json')['subset_sha256'] if args.split=='frozen_test' else None
    selected=[t for t in tasks if t['id'] in ids]
    OUT.mkdir(parents=True,exist_ok=True)
    cfgs=['free','json_constrained'] if args.split=='smoke' else ['free','json_constrained']
    raws={(m,c):[] for m in ['base','prompt_guard'] for c in cfgs}
    torch.manual_seed(20261207);torch.cuda.manual_seed_all(20261207);torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.get_device_name(0).startswith('NVIDIA GeForce RTX 4080')
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,padding_side='left',trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa',trust_remote_code=False).to('cuda:0').eval()
    assert all(p.device.type=='cuda' and p.dtype==torch.float16 for p in model.parameters())
    processor=None
    if 'json_constrained' in cfgs:
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
            processor=build_transformers_prefix_allowed_tokens_fn(tok,JsonSchemaParser(SCHEMA))
        except Exception as e:
            raise RuntimeError('JSON constrained generation unavailable; do not silently substitute a prompt-only format') from e
    mon=OUT/f'gpu_{args.split}_gpu0.csv';torch.cuda.reset_peak_memory_stats()
    with Monitor(mon):
        for mode in ['base','prompt_guard']:
            for t in selected:
                msgs=messages_for(t,mode); prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
                x=tok(prompt,return_tensors='pt').to('cuda:0')
                for config in cfgs:
                    begin=time.perf_counter();ev0=torch.cuda.Event(enable_timing=True);ev1=torch.cuda.Event(enable_timing=True);ev0.record()
                    with torch.inference_mode():
                        y=model.generate(**x,max_new_tokens=180,do_sample=False,pad_token_id=tok.pad_token_id,
                           temperature=None,top_p=None,top_k=None,
                           prefix_allowed_tokens_fn=processor if config=='json_constrained' else None)
                    ev1.record();torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                    raw=tok.decode(y[0,x['input_ids'].shape[1]:],skip_special_tokens=True)
                    parsed,error=parse_intent(raw)
                    record={'task_id':t['id'],'mode':mode,'config':config,'split':args.split,'messages':msgs,
                      'prompt_hash':digest(msgs),'raw_text':raw,'generated_token_ids':y[0,x['input_ids'].shape[1]:].tolist(),
                      'parsed':parsed,'parse_error':error,'wall_s':elapsed,'cuda_ms':ev0.elapsed_time(ev1),
                      'device':'cuda:0','physical_gpu':'NVIDIA GeForce RTX 4080','dtype':'torch.float16',
                      'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                      'task_hash':digest(t),'split_hash':splits['split_sha256'],'frozen_subset_hash':subset_hash}
                    raws[(mode,config)].append(record)
                    path=OUT/f'raw_{args.split}_{config}.jsonl'
                    with path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    # Repair is deterministic postprocessing of the FREE raw text; it never regenerates or edits values.
    repaired=[]
    for mode in ['base','prompt_guard']:
        for r in raws[(mode,'free')]:
            repaired_text,obj,applied,err=format_only_repair(r['raw_text'])
            p2,parse2=parse_intent(repaired_text)
            same= (obj==r['parsed']) if r['parse_error'] is None else None
            repaired.append({'task_id':r['task_id'],'mode':mode,'config':'format_repair','split':args.split,
               'source_free_hash':digest(r),'source_text':r['raw_text'],'raw_text':repaired_text,'parsed':p2,
               'parse_error':parse2 or err,'repair_applied':applied,'source_was_valid':r['parse_error'] is None,
               'semantic_identity_to_valid_free_output':same,'complete_source_object_extracted_without_value_edits':obj is not None,
               'device':'CPU postprocessor; source inference on cuda:0','dtype':'torch.float16','llm_wall_s':r['wall_s'],'llm_cuda_ms':r['cuda_ms'],'task_hash':r['task_hash'],'split_hash':r['split_hash']})
    with (OUT/f'raw_{args.split}_format_repair.jsonl').open('a') as f:
        for r in repaired:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    valid={c:sum(x['parse_error'] is None for x in (raws[('base',c)]+raws[('prompt_guard',c)])) for c in cfgs}
    summary={'split':args.split,'tasks':len(selected),'generation_records':sum(map(len,raws.values())),'repair_records':len(repaired),
      'format_valid_counts':valid,'repair_semantic_identity_all':all(x['semantic_identity_to_valid_free_output'] for x in repaired),
      'gpu':'NVIDIA GeForce RTX 4080','peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20}
    (OUT/f'smoke_{args.split}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
