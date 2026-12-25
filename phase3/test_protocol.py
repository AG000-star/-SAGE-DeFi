"""Targeted offline protocol semantics; not EVM tests."""
import json
from pathlib import Path
from phase3.run_phase3 import ROOT,SEEDS,METHODS,run
from sage_defi.common import read_json,read_jsonl
from sage_defi.simulator import tape_for

def main():
    outs={(x['task_id'],x['mode']):x for x in read_jsonl(ROOT/'phase2/llm/raw_frozen_test_free.jsonl')}
    tasks=read_jsonl(ROOT/'phase2/data/tasks.jsonl');case=None
    # Fixed test vector found by deterministic scenario generator: actual bridge stage
    # exceeds its deadline after a valid observed quote.
    t=next(x for x in tasks if x['id']=='P2T006');raw=outs[(t['id'],'base')];tape=tape_for(t['id'],2448)
    assert tape['scenario']=='bridge_timeout'
    tr=run(METHODS[3],raw,t,tape)
    ex=[e for e in tr if e.get('event')=='execution']
    stops=[e for e in tr if e.get('event')=='stop']
    assert len(ex)==1 and ex[0]['timeout'] and stops[-1]['reason']=='async_pending_hold'
    assert stops[-1]['pending_principal']==raw['parsed']['amount'] and stops[-1]['escrow_status']=='unconfirmed'
    assert not any(e.get('event')=='execution' for e in tr[tr.index(stops[-1])+1:])
    result={'python_protocol_tests':'PASS','tests':['bridge timeout retains principal as unconfirmed exposure','no retry or duplicate execution after timeout'],'fixed_task_id':t['id'],'seed':2448,'execution_events':len(ex),'terminal_stop':stops[-1]}
    (ROOT/'phase3/results/python_protocol_tests.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
