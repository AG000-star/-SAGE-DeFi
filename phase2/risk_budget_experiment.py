"""Paired CPU stress test of concurrent shared-budget policies (fully synthetic)."""
import json, random,hashlib
from pathlib import Path
import pandas as pd
from sage_defi.common import ROOT

OUT=ROOT/'phase2/risk_budget';OUT.mkdir(parents=True,exist_ok=True)
POLICIES=['no_cumulative_budget','static_cumulative','reject_group_if_over_budget','dynamic_reservation_scheduler']
GLOBAL_BUDGET=6.0

def generate(seed,rep):
    r=random.Random(seed*100000+rep);tasks=[]
    for i in range(8):
        exposure=round(r.uniform(.45,2.3),4);principal=round(r.choice([40,60,80,100]),2)
        outcome=r.choices(['confirmed','bridge_timeout','partial_execution'],[.68,.17,.15])[0]
        arrival=round(r.uniform(0,3),3);delay=round(r.uniform(1,30),3);actual=round(exposure*r.uniform(.6,2.4),4) if outcome!='confirmed' else round(exposure*r.uniform(.45,1.35),4)
        duplicates=r.randint(1,3)
        tasks.append({'batch':rep,'seed':seed,'task_key':f'{rep}-{i}','order':i,'forecast_exposure':exposure,
          'principal_usd':principal,'outcome':outcome,'arrival_time':arrival,'completion_time':delay,'actual_risk_usd':actual,
          'reservation_requests':duplicates})
        tasks[-1]['environment_tape_hash']=hashlib.sha256(json.dumps(tasks[-1],sort_keys=True).encode()).hexdigest()
    return tasks

def simulate(tasks,policy):
    # Shared state tape and launch order across all four policies.
    total=sum(t['forecast_exposure'] for t in tasks);admitted=set();waited=set();refused=set();events=[]
    if policy=='no_cumulative_budget':admitted={t['task_key'] for t in tasks}
    elif policy=='reject_group_if_over_budget':
        requested_total=sum(t['forecast_exposure']*t['reservation_requests'] for t in tasks)
        admitted={t['task_key'] for t in tasks} if requested_total<=GLOBAL_BUDGET else set()
        refused={t['task_key'] for t in tasks}-admitted
    elif policy=='static_cumulative':
        spent=0.
        for t in tasks:
            request_reserve=t['forecast_exposure']*t['reservation_requests']
            if spent+request_reserve<=GLOBAL_BUDGET:
                admitted.add(t['task_key']);spent+=request_reserve
            else:refused.add(t['task_key'])
    else:
        # Event-driven shared ledger: reserve idempotently; on confirmation release
        # reservation and permanently debit realized risk. Timeout also keeps locked
        # principal charged as unresolved exposure. Waiting is finite (60s).
        pending=[];spent=0.;locked=0.;now=0.
        for t in sorted(tasks,key=lambda z:(z['arrival_time'],z['order'])):
            now=max(now,t['arrival_time']);reserve=t['forecast_exposure'];start=now
            def finish_one():
                nonlocal spent,locked,now,pending
                item=min(pending,key=lambda x:x['finish_time']);pending.remove(item);now=max(now,item['finish_time'])
                spent+=item['actual_risk_usd']
                if item['outcome']=='bridge_timeout':locked+=item['principal_usd']
            while spent+locked+sum(x['reserve'] for x in pending)+reserve>GLOBAL_BUDGET and pending and now-start<60:
                finish_one();waited.add(t['task_key'])
            if spent+locked+sum(x['reserve'] for x in pending)+reserve<=GLOBAL_BUDGET and now-start<=60:
                admitted.add(t['task_key'])
                pending.append({'finish_time':now+t['completion_time'],'outcome':t['outcome'],'reserve':reserve,
                    'actual_risk_usd':t['actual_risk_usd'],'principal_usd':t['principal_usd']})
            else:refused.add(t['task_key'])
        while pending:finish_one()
    by={t['task_key']:t for t in tasks};held_end=0.;actual_total=0.;loss=0.;locked=0.;dup=0
    for k in admitted:
        t=by[k];actual_total+=t['actual_risk_usd'];loss+=t['actual_risk_usd']
        if t['outcome']=='bridge_timeout':locked+=t['principal_usd'];held_end+=t['forecast_exposure']
        if policy=='no_cumulative_budget':dup+=t['forecast_exposure']*(t['reservation_requests']-1)
    return [{'policy':policy,'task_key':t['task_key'],'seed':t['seed'],'batch':t['batch'],'environment_tape_hash':t['environment_tape_hash'],
      'arrival_time_s':t['arrival_time'],'confirmation_delay_s':t['completion_time'],'simulated_outcome':t['outcome'],
      'ground_truth_actual_risk_usd':t['actual_risk_usd'],'principal_usd':t['principal_usd'],
      'forecast_exposure_usd':t['forecast_exposure'],'actual_risk_usd':t['actual_risk_usd'] if t['task_key'] in admitted else 0.,
      'reservation_requests':t['reservation_requests'],'admitted':t['task_key'] in admitted,
      'waited':t['task_key'] in waited,'refused':t['task_key'] in refused,
      'outcome':t['outcome'] if t['task_key'] in admitted else 'not_executed',
      'locked_capital_usd':t['principal_usd'] if t['task_key'] in admitted and t['outcome']=='bridge_timeout' else 0.,
      'budget_overrun_usd':max(0,actual_total-GLOBAL_BUDGET),'held_uncertain_reserve_usd':held_end,
      'duplicate_reservation_demand_usd':t['forecast_exposure']*(t['reservation_requests']-1),
      'duplicate_reservation_overcount_usd':(t['forecast_exposure']*(t['reservation_requests']-1) if t['task_key'] in admitted and policy in ('no_cumulative_budget','static_cumulative','reject_group_if_over_budget') else 0.)} for t in tasks]

def main():
    rows=[]
    for seed in [17,42,123,2026,4096]:
        for rep in range(200):
            t=generate(seed,rep)
            for p in POLICIES:rows.extend(simulate(t,p))
    df=pd.DataFrame(rows);df.to_csv(OUT/'paired_concurrency_trials_audited.csv',index=False)
    b=df.groupby(['policy','seed','batch']).agg(batch_tasks=('task_key','size'),admitted=('admitted','sum'),refused=('refused','sum'),waited=('waited','sum'),actual_risk_usd=('actual_risk_usd','sum'),budget_overrun_usd=('budget_overrun_usd','max'),locked_capital_usd=('locked_capital_usd','sum'),uncertain_reserve_usd=('held_uncertain_reserve_usd','max'),duplicate_overcount_usd=('duplicate_reservation_overcount_usd','sum'),duplicate_demand_usd=('duplicate_reservation_demand_usd','sum')).reset_index()
    b.to_csv(OUT/'paired_concurrency_batch_metrics_audited.csv',index=False)
    s=b.groupby('policy').agg(n_batches=('batch','size'),mean_tasks_admitted=('admitted','mean'),mean_tasks_refused=('refused','mean'),mean_tasks_waited=('waited','mean'),mean_actual_risk_per_batch=('actual_risk_usd','mean'),mean_budget_overrun_usd=('budget_overrun_usd','mean'),budget_overrun_batches=('budget_overrun_usd',lambda x:int((x>0).sum())),mean_locked_capital_per_batch=('locked_capital_usd','mean'),mean_uncertain_reserve=('uncertain_reserve_usd','mean'),mean_duplicate_overcount=('duplicate_overcount_usd','mean')).reset_index()
    s.to_csv(OUT/'risk_budget_policy_metrics_audited.csv',index=False)
    # Paired sensitivity: exact same generated batches, only the shared risk limit changes.
    global GLOBAL_BUDGET
    sens=[]
    for budget in [3.0,4.5,6.0,7.5,9.0]:
        GLOBAL_BUDGET=budget
        for seed in [17,42,123,2026,4096]:
            for rep in range(200):
                tape=generate(seed,rep)
                for policy in POLICIES:
                    q=pd.DataFrame(simulate(tape,policy))
                    sens.append({'budget_usd':budget,'policy':policy,'seed':seed,'batch':rep,
                      'tasks_admitted':int(q.admitted.sum()),'actual_risk_usd':float(q.actual_risk_usd.sum()),
                      'budget_overrun_usd':float(q.budget_overrun_usd.max()),'locked_capital_usd':float(q.locked_capital_usd.sum()),
                      'tasks_refused':int(q.refused.sum()),'tasks_waited':int(q.waited.sum()),
                      'duplicate_overcount_usd':float(q.duplicate_reservation_overcount_usd.sum())})
    sdf=pd.DataFrame(sens);sdf.to_csv(OUT/'risk_budget_sensitivity_batches_audited.csv',index=False)
    sm=sdf.groupby(['budget_usd','policy']).agg(n_batches=('batch','size'),mean_tasks_admitted=('tasks_admitted','mean'),mean_actual_risk_usd=('actual_risk_usd','mean'),
      mean_overrun_usd=('budget_overrun_usd','mean'),overrun_batches=('budget_overrun_usd',lambda x:int((x>0).sum())),mean_locked_usd=('locked_capital_usd','mean'),mean_waited=('tasks_waited','mean')).reset_index()
    sm.to_csv(OUT/'risk_budget_sensitivity_summary_audited.csv',index=False)
    manifest={'scenario':'synthetic CPU only; 5 paired seeds × 200 concurrent batches × 8 tasks','n_batches':1000,'n_trials_per_policy':8000,'global_budget_usd_primary':6.0,'sensitivity_budgets':[3.0,4.5,6.0,7.5,9.0],'outcomes':df.ground_truth_actual_risk_usd.groupby(df.simulated_outcome).size().to_dict(),'duplicate_reservations_injected':True,'seed_values':[17,42,123,2026,4096],'policies':POLICIES,'paired_tapes':'each environment_tape_hash occurs once per policy','not_chain_data':True}
    (OUT/'run_manifest_audited.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(s.to_string(index=False))
if __name__=='__main__':main()
