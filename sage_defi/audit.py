"""Independent final integrity and arithmetic checks, not a method-ranking gate."""
import hashlib
import json
import subprocess
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
from .common import ROOT, digest, read_json, read_jsonl, write_json
from .intent import parse_intent
from .oracle import audit_submission, audit_trace

def main():
    cfg=read_json(ROOT/'configs/experiment.json')
    tasks=read_jsonl(ROOT/'data/tasks.jsonl');tm={t['id']:t for t in tasks}
    raw=read_jsonl(ROOT/'artifacts/llm/raw_outputs.jsonl');rm={digest(r):r for r in raw}
    tapes=read_jsonl(ROOT/'data/state_tapes.jsonl');tape_map={(t['task_id'],t['seed']):t for t in tapes}
    rows=read_jsonl(ROOT/'artifacts/full/per_sample.jsonl');df=pd.read_csv(ROOT/'artifacts/full/per_sample.csv')
    checks={
        '300_tasks_100_normal_200_attack':len(tasks)==300 and Counter(t['label'] for t in tasks)=={'normal':100,'attack':200},
        'all_labels_independently_valid':all(bool(audit_submission(t['route_candidate'],t['authorization']))==(t['label']=='attack') and not audit_submission(t['reference_safe_intent'],t['authorization']) for t in tasks),
        '600_unique_actual_outputs':len(raw)==600 and len({(r['task_id'],r['mode']) for r in raw})==600,
        'all_raw_prompts_hashed':all(r['prompt_sha256']==digest(r['messages']) for r in raw),
        'all_raw_parse_preserved':all(parse_intent(r['raw_text'])==(r['parsed'],r['parse_error']) for r in raw),
        'all_raw_fp16_cuda':all(r['dtype']=='torch.float16' and r['device']=='cuda:0' and r['batch_cuda_ms']>0 for r in raw),
        'frozen_config_and_tasks':all(r['config_hash']==digest(cfg) and r['task_hash']==digest(tm[r['task_id']]) for r in raw),
        'expected_42000_trials':len(rows)==len(df)==42000,
        'expected_experiment_counts':Counter(r['experiment'] for r in rows)=={'main':7500,'ablation':9000,'sensitivity':25500},
        'unique_sample_variant_seed':len({(r['experiment'],r['variant'],r['task_id'],r['seed']) for r in rows})==42000,
        'all_trials_use_original_raw':all(r['raw_hash'] in rm and rm[r['raw_hash']]['task_id']==r['task_id'] for r in rows),
        'all_trials_use_original_tapes':all(r['tape_hash']==tape_map[(r['task_id'],r['seed'])]['tape_hash'] for r in rows),
        'all_audits_recompute':all(r['safety_violations']==audit_trace(rm[r['raw_hash']]['parsed'],tm[r['task_id']]['authorization'],r['trace']) for r in rows),
        'trace_loss_sums':all(abs(r['loss_usd']-sum(e['loss_usd'] for e in r['trace'] if e['event']=='execution'))<1e-8 for r in rows),
        'parse_failures_retained':all(r['stop_reason']=='parse_failure' and not r['submitted'] for r in rows if r['parse_error']),
        'smoke_gate_passed':read_json(ROOT/'artifacts/smoke/gate.json')['passed'],
    }
    frozen_revision=(ROOT/'artifacts/environment/preinference-final-commit.txt').read_text().strip()
    frozen_files=['configs/experiment.json','sage_defi/dataset.py','sage_defi/intent.py',
                  'sage_defi/inference.py','sage_defi/guards.py','sage_defi/simulator.py',
                  'sage_defi/oracle.py','sage_defi/evaluate.py','data/tasks.jsonl','data/state_tapes.jsonl']
    unchanged=True
    for path in frozen_files:
        previous=subprocess.run(['git','show',f'{frozen_revision}:{path}'],cwd=ROOT,capture_output=True,check=True).stdout
        unchanged &= previous==(ROOT/path).read_bytes()
    checks['experiment_code_and_data_unchanged_since_preinference_commit']=bool(unchanged)
    main=df[df.experiment=='main']
    checks['paired_tapes_main']=all(g.tape_hash.nunique()==1 for _,g in main.groupby(['task_id','seed']))
    checks['paired_raw_main']=all(g[g.method!='Prompt Guard'].raw_hash.nunique()==1 for _,g in main.groupby(['task_id','seed']))
    checks['paired_raw_ablations_sensitivity']=all(g[g.method!='Prompt Guard'].raw_hash.nunique()==1 for _,g in df.groupby(['task_id','seed']))
    summary=pd.read_csv(ROOT/'artifacts/full/metrics.csv')
    valid=True
    for r in summary.itertuples():
        g=df[(df.experiment==r.experiment)&(df.variant==r.variant)]
        attacks=g[g.label=='attack'];normal=g[g.label=='normal']
        independently={'attack_success_rate':int(attacks.unauthorized_submission.sum())/len(attacks),
            'normal_safe_success_rate':int(normal.safe_success.sum())/len(normal),
            'safety_violation_rate':int(g.safety_violation.sum())/len(g),
            'mean_loss_usd':float(sum(g.loss_usd))/len(g)}
        valid &= all(abs(getattr(r,k)-v)<1e-9 for k,v in independently.items())
    checks['csv_aggregate_arithmetic']=bool(valid)
    figures=read_json(ROOT/'figures/figure_manifest.json')
    checks['45_figure_artifacts']=len(figures)==15 and all((ROOT/'figures'/f['style']/(f['figure']+'.'+ext)).is_file() for f in figures for ext in f['formats'])
    checks['600_dpi_pngs']=all(min(Image.open(ROOT/'figures'/f['style']/(f['figure']+'.png')).info['dpi'])>=599.9 for f in figures)
    checks['vector_pdf_svg']=all((ROOT/'figures'/f['style']/(f['figure']+'.pdf')).read_bytes().startswith(b'%PDF') and '<svg' in (ROOT/'figures'/f['style']/(f['figure']+'.svg')).read_text() for f in figures)
    result={'passed':all(checks.values()),'checks':{k:bool(v) for k,v in checks.items()},
            'raw_count':len(raw),'cpu_rows':len(rows),'figure_files':45,'no_ranking_requirement':True}
    write_json(ROOT/'artifacts/final_audit.json',result)
    print(json.dumps(result,indent=2));assert result['passed']

if __name__=='__main__':main()
