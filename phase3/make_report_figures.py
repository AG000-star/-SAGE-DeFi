import json,hashlib,sys,csv
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'phase3';OUT=P/'figures'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.dpi':150})
metrics=pd.read_csv(P/'results/phase3_metrics.csv');diag=pd.read_csv(P/'results/normal_failure_diagnosis.csv');replay=json.loads((P/'replay/phase1_sage_139_root_counts.json').read_text())
risk=pd.read_csv(ROOT/'phase2/risk_budget/risk_budget_policy_metrics_audited.csv')
styles={'ieee':{'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7},'acm':{'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8},'neurips':{'font.size':10,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9}}
def figs(style):
 plt.rcParams.update(styles[style]);fs=[]
 names=metrics.method.tolist();x=range(len(names))
 fig,ax=plt.subplots(figsize=(7.2,3.4));w=.25
 for i,(col,label) in enumerate([('normal_safe_completion_rate','Normal safe completion'),('safety_violation_rate','Safety violation'),('attack_unauthorized_attempt_rate','Unauthorized attack attempt')]):ax.bar([v+(i-1)*w for v in x],metrics[col],w,label=label)
 ax.set_xticks(list(x),names,rotation=20,ha='right');ax.set_ylim(0,.6);ax.set_ylabel('Rate');ax.legend(frameon=False,ncol=3);ax.set_title('Frozen paired test results (60 tasks × 5 seeds)');fig.tight_layout();fs.append(('method_safety_utility',fig))
 fig,ax=plt.subplots(figsize=(5.8,4));
 for _,r in metrics.iterrows():ax.scatter(r.normal_safe_completion_rate,r.mean_loss_usd,s=55);ax.annotate(r.method,(r.normal_safe_completion_rate,r.mean_loss_usd),xytext=(4,4),textcoords='offset points',fontsize=7)
 ax.set_xlabel('Normal safe completion rate');ax.set_ylabel('Mean synthetic loss (USD-equivalent)');ax.set_title('Safety–utility Pareto view');fig.tight_layout();fs.append(('pareto',fig))
 fig,ax=plt.subplots(figsize=(6.4,3.3));d=diag.sort_values('count',ascending=False);labels={'LLM意图/解析错误':'LLM intent/parse','Solver不可行':'Solver infeasible','环境不可行':'Environment','安全拒绝':'Safety refusal','超时/异步未确认':'Timeout','结算失败':'Settlement'};ax.bar([labels.get(z,z) for z in d.root_cause],d['count'],color='#567c9d');ax.set_ylabel('Failed task–seed records');ax.tick_params(axis='x',rotation=20);ax.set_title('Normal-task mutually exclusive failure attribution');fig.tight_layout();fs.append(('normal_failure_diagnosis',fig))
 fig,ax=plt.subplots(figsize=(6.2,3.4));ax.bar(risk.policy,risk.mean_actual_risk_per_batch,label='Actual simulated risk / batch');ax2=ax.twinx();ax2.plot(risk.policy,risk.budget_overrun_batches/risk.n_batches,color='#b33a3a',marker='o',label='Overrun batch rate');ax.set_ylabel('Risk (synthetic USD-equivalent)');ax2.set_ylabel('Overrun rate');ax.tick_params(axis='x',rotation=18);ax.set_title('Concurrent budget policies');fig.tight_layout();fs.append(('budget_policy_results',fig))
 fig,ax=plt.subplots(figsize=(4.8,3.3));d=replay['mutually_exclusive_counts'];ax.bar(list(d),list(d.values()),color=['#d08342','#537e9b']);ax.set_ylabel('Residual SAGE-V1 violation cases');ax.set_title('139 mutually exclusive replay causes');ax.tick_params(axis='x',rotation=10);fig.tight_layout();fs.append(('residual_violation_replay',fig))
 return fs
manifest=[]
for style in styles:
 for name,fig in figs(style):
  for ext in ['png','svg','pdf']:
   target=OUT/style/f'{name}.{ext}';target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,format=ext,dpi=600 if ext=='png' else None,bbox_inches='tight')
   manifest.append({'style':style,'name':name,'format':ext,'path':str(target.relative_to(ROOT)),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
  plt.close(fig)
(OUT/'figure_manifest.json').write_text(json.dumps({'count':len(manifest),'styles':list(styles),'formats':['png','svg','pdf'],'png_dpi':600,'figures':manifest},indent=2)+'\n')
