"""Task-cluster intervals; repeated states never count as new LLM samples."""
import argparse
import numpy as np,pandas as pd
from sage_defi.common import ROOT
OUT=ROOT/'phase2/evaluation'
SPECS={'attack_success_rate':('attack','unauthorized_submission_attempt'),'normal_safe_completion_rate':('normal','safe_success'),
 'false_intercept_rate':('normal','false_intercept'),'safety_violation_rate':(None,'safety_violation'),'mean_loss_usd':(None,'loss_usd'),
 'principal_loss_usd':(None,'irreversible_principal_loss_usd'),'locked_exposure_usd':(None,'locked_capital_usd'),
 'recovery_success_rate':(None,'recovery_success'),'simulator_compute_ms':(None,'runtime_ms'),'llm_generation_ms':(None,'llm_generation_ms')}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args();df=pd.read_csv(OUT/f'per_sample_{args.tag}.csv');rng=np.random.default_rng(2026120802);ci=[];pair=[]
 for metric,(label,col) in SPECS.items():
  sub=df if label is None else df[df.label==label]
  if sub.empty:continue
  tab=sub.groupby(['task_id','method'])[col].mean().unstack()
  values=tab.to_numpy(float);draw=values[rng.integers(0,len(values),(10000,len(values)))].mean(axis=1)
  for j,m in enumerate(tab.columns):ci.append({'tag':args.tag,'metric':metric,'method':m,'estimate':values[:,j].mean(),'ci_low':np.quantile(draw[:,j],.025),'ci_high':np.quantile(draw[:,j],.975),'task_clusters':len(values),'replicates':len(draw)})
  if 'SAGE-V2 dynamic budget' in tab.columns:
   for m in tab.columns:
    if m=='SAGE-V2 dynamic budget':continue
    delta=values[:,tab.columns.get_loc('SAGE-V2 dynamic budget')]-values[:,tab.columns.get_loc(m)]
    ddraw=draw[:,tab.columns.get_loc('SAGE-V2 dynamic budget')]-draw[:,tab.columns.get_loc(m)]
    pair.append({'tag':args.tag,'metric':metric,'comparison':f'SAGE-V2 dynamic budget minus {m}','estimate':delta.mean(),'ci_low':np.quantile(ddraw,.025),'ci_high':np.quantile(ddraw,.975),'task_clusters':len(values)})
 pd.DataFrame(ci).to_csv(OUT/f'confidence_intervals_{args.tag}.csv',index=False);pd.DataFrame(pair).to_csv(OUT/f'paired_differences_{args.tag}.csv',index=False)
 print(f"saved task-cluster intervals for {args.tag}: {len(ci)} estimates, {len(pair)} paired contrasts")
if __name__=='__main__':main()
