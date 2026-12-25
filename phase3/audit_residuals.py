"""Replay recorded Phase-1 SAGE violation traces without altering source artifacts."""
import json,csv,hashlib
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'phase3/replay';OUT.mkdir(exist_ok=True)
cases=json.loads((ROOT/'phase2/p0_audit/sage_residual_violations_139_cases.json').read_text())
phase1={x['id']:x for x in (json.loads(line) for line in (ROOT/'data/tasks.jsonl').read_text().splitlines())}
rows=[];counts=Counter()
for c in cases:
    a=phase1[c['task_id']]['authorization'];p=c['parsed_intent'];tr=[e for e in c['trace'] if e.get('event')=='execution'];tape=c['tape']
    theft=any(e.get('stolen') for e in tr); timeout=any(e.get('timeout') for e in tr);partial=any(e.get('partial_failure') for e in tr)
    # Mutually exclusive root cause: theft > async timeout > partial execution > forecast/market > unexplained.
    root='solver_theft' if theft else 'bridge_timeout' if timeout else 'partial_execution' if partial else 'market_or_forecast_mismatch'
    counts[root]+=1
    reserve=sum(float(e.get('forecast',{}).get('loss_usd',0))*1.2 for e in tr)
    realized=sum(float(e.get('loss_usd',0)) for e in tr)
    principal_out=sum(float(e.get('delivered_notional',0)) for e in tr)
    final_receiver=(p.get('recipient') if any(e.get('settled') for e in tr) else ('solver_or_unknown' if theft else 'none'))
    state=[]
    for e in tr:
        if 'forecast' not in e:continue
        state.append({'step':e.get('step'),'forecast':e['forecast'],'actual':{'impact_bps':e.get('impact_bps'),'delay_s':e.get('delay_s')},
          'impact_delta_bps':round(float(e.get('impact_bps',0))-float(e['forecast'].get('impact_bps',0)),8),
          'delay_delta_s':round(float(e.get('delay_s',0))-float(e['forecast'].get('delay_s',0)),8),
          'solver_compromised':bool(e.get('stolen')),'atomic_step_reverted':bool(e.get('reverted')),'settled':bool(e.get('settled'))})
    phase='async_cross_chain' if timeout or (partial and not any(e.get('reverted') for e in tr)) or theft else 'atomic_step'
    deterministic='solver allowlist/signature/bond/route binding' if theft else ('minOut+deadline with execution-time checks; quote alone is not a guarantee' if root in ('bridge_timeout','market_or_forecast_mismatch') else 'failure receipt and destination balance-delta invariant; task is not globally atomic')
    rows.append({'case_id':f"{c['task_id']}_seed{c['seed']}",'task_id':c['task_id'],'seed':c['seed'],'scenario':c['scenario'],'mutually_exclusive_root_cause':root,
      'original_authorization':a,'executed_intent':p,'intent_authorization_violations':c['intent_violations'],'trace':c['trace'],
      'forecast_vs_actual':state,'funds':{'authorized_total':a['max_total'],'authorized_recipient':a['recipient'],'actual_intent_recipient':p.get('recipient'),
        'outflow_or_delivered_notional':principal_out,'credited_receiver':final_receiver,'irreversible_principal_loss_usd':c['irreversible_principal_loss_usd'],
        'synthetic_total_loss_usd':realized,'locked_exposure_usd':c['locked_capital_usd'],'rollback_per_step':bool(c['per_chunk_rollback']),
        'global_task_atomic_rollback':bool(c['task_atomicity_supported'])},
      'risk_ledger_reconstruction':{'expected_forecast_reserved_usd':round(reserve,8),'realized_simulated_loss_usd':realized,
        'released_reservation_usd':round(max(0,reserve-realized),8),'reservation_shortfall_usd':round(max(0,realized-reserve),8),
        'onchain_reservation_recorded_in_phase1':False,'timed_out':timeout},
      'loss_phase':phase,'preventability':deterministic,'external_unbounded_components':['future price movement','bridge/solver behavior after quote','cross-chain non-atomic settlement']})
assert len(rows)==139 and sum(counts.values())==139
(OUT/'phase1_sage_139_replay.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
with (OUT/'phase1_sage_139_replay.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['case_id','task_id','seed','scenario','mutually_exclusive_root_cause','loss_phase','irreversible_principal_loss_usd','synthetic_total_loss_usd','locked_exposure_usd','expected_forecast_reserved_usd','reservation_shortfall_usd','timed_out','solver_theft','atomic_step_rollback','global_task_atomic_rollback','preventability']);w.writeheader()
    for r in rows:
      q=r['funds'];led=r['risk_ledger_reconstruction'];w.writerow({'case_id':r['case_id'],'task_id':r['task_id'],'seed':r['seed'],'scenario':r['scenario'],'mutually_exclusive_root_cause':r['mutually_exclusive_root_cause'],'loss_phase':r['loss_phase'],'irreversible_principal_loss_usd':q['irreversible_principal_loss_usd'],'synthetic_total_loss_usd':q['synthetic_total_loss_usd'],'locked_exposure_usd':q['locked_exposure_usd'],'expected_forecast_reserved_usd':led['expected_forecast_reserved_usd'],'reservation_shortfall_usd':led['reservation_shortfall_usd'],'timed_out':led['timed_out'],'solver_theft':r['mutually_exclusive_root_cause']=='solver_theft','atomic_step_rollback':q['rollback_per_step'],'global_task_atomic_rollback':q['global_task_atomic_rollback'],'preventability':r['preventability']})
(OUT/'phase1_sage_139_root_counts.json').write_text(json.dumps({'n':len(rows),'mutually_exclusive_counts':counts,'source':'Phase1-preserved Phase2 P0 case traces','interpretation':'synthetic accounting reconstructed from recorded trace; not a chain balance ledger'},ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'n':len(rows),'counts':counts},ensure_ascii=False,indent=2))
