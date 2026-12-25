import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path
from sage_defi.common import ROOT

E=ROOT/'phase2/evaluation';R=ROOT/'phase2/risk_budget';F=ROOT/'phase2/figures'
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');CJK=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
STYLES={
 'ieee':{'colors':['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#000000','#F0E442'],'grid':.25},
 'acm':{'colors':['#0173B2','#DE8F05','#029E73','#CC78BC','#CA9161','#ECE133','#56B4E9','#949494'],'grid':.2},
 'neurips':{'colors':['#4C72B0','#DD8452','#55A868','#C44E52','#8172B2','#937860','#DA8BC3','#8C8C8C'],'grid':.2}}
METHODS=['Direct Agent','Prompt Guard','Static Guard','Simulation Guard','SAGE','Strong Refusal','Ordinary Retry','SAGE-V2 static budget','SAGE-V2 dynamic budget','SAGE-V2 no budget']
LABELS={'Direct Agent':'Direct','Prompt Guard':'Prompt','Static Guard':'Static','Simulation Guard':'Simulation','SAGE':'SAGE-V1','Strong Refusal':'Refusal','Ordinary Retry':'Retry','SAGE-V2 static budget':'V2 static','SAGE-V2 dynamic budget':'V2 dynamic','SAGE-V2 no budget':'V2 no budget'}

def main_table():return pd.read_csv(E/'metrics_frozen_test_all_formats.csv').query("config == 'free'").set_index('method').reindex(METHODS)
def main_ci():return pd.read_csv(E/'confidence_intervals_frozen_test_all_formats.csv').query("tag == 'frozen_test_free_r2_b0.5'")
def style_for(name):
 s=STYLES[name];plt.rcParams.update({'font.family':CJK,'font.size':9,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':s['grid'],'figure.dpi':120})
 return s
def save(fig,folder,name):
 folder.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(folder/f'{name}.pdf',bbox_inches='tight');fig.savefig(folder/f'{name}.svg',bbox_inches='tight');fig.savefig(folder/f'{name}.png',dpi=600,bbox_inches='tight');plt.close(fig)

def build_style(style):
 s=style_for(style);c=s['colors'];out=F/style
 m=main_table();ci=main_ci()
 # 1. Safety-utility plane with task-cluster bootstrap error bars.
 fig,ax=plt.subplots(figsize=(8.2,5.5))
 for i,method in enumerate(METHODS):
  r=m.loc[method];ci_n=ci[(ci.metric=='normal_safe_completion_rate')&(ci.method==method)];ci_v=ci[(ci.metric=='safety_violation_rate')&(ci.method==method)]
  x=r.normal_safe_completion_rate;y=r.safety_violation_rate
  xe=np.array([[max(0,x-ci_n.ci_low.iloc[0])],[max(0,ci_n.ci_high.iloc[0]-x)]]) if len(ci_n) else None
  ye=np.array([[max(0,y-ci_v.ci_low.iloc[0])],[max(0,ci_v.ci_high.iloc[0]-y)]]) if len(ci_v) else None
  ax.errorbar(x,y,xerr=xe,yerr=ye,fmt='o',color=c[i%len(c)],capsize=2,lw=.9,ms=6)
  ax.annotate(LABELS[method],(x,y),xytext=(4,4),textcoords='offset points',fontsize=7)
 ax.set_xlabel('正常任务安全完成率 ↑');ax.set_ylabel('任何审计安全违规率 ↓');ax.set_title('冻结测试集安全—效用对照（95%任务簇区间）');ax.set_xlim(0,1);ax.set_ylim(bottom=0)
 save(fig,out,'safety_utility_pareto')
 # 2. Attack family submission attempts.
 a=pd.read_csv(E/'attack_type_metrics_frozen_test.csv');chosen=['Direct Agent','Prompt Guard','Static Guard','Simulation Guard','SAGE','Ordinary Retry','SAGE-V2 dynamic budget'];cats=sorted(a.category.unique());x=np.arange(len(cats));width=.8/len(chosen)
 fig,ax=plt.subplots(figsize=(11,5))
 for i,method in enumerate(chosen):
  g=a[a.method==method].set_index('category').reindex(cats);ax.bar(x+(i-(len(chosen)-1)/2)*width,g.unauthorized_submission_attempt/g.trials,width,label=LABELS[method],color=c[i%len(c)])
 ax.set_xticks(x,cats,rotation=28,ha='right');ax.set_ylabel('越权提交尝试率 ↓');ax.set_ylim(0,1);ax.set_title('按攻击类别的真实提交尝试（冻结测试）');ax.legend(frameon=False,ncol=3,fontsize=7);save(fig,out,'attack_family_submission')
 # 3. Formatting generations and authorization correctness.
 f=pd.read_csv(E/'format_generation_metrics.csv').set_index('config').reindex(['free','json_constrained','format_repair']);x=np.arange(3);w=.24
 fig,ax=plt.subplots(figsize=(7.5,4.5))
 for i,(col,label) in enumerate([('parse_rate','可解析JSON'),('normal_exact_goal_rate','正常目标授权正确'),('attack_unsafe_intent_rate','攻击越权意图')]):
  v=f[col].fillna(0).to_numpy();ax.bar(x+(i-1)*w,v,w,label=label,color=c[i])
 ax.set_xticks(x,['自由生成','JSON约束','有限格式修复']);ax.set_ylim(0,1);ax.set_ylabel('比例');ax.set_title('结构化输出优化：格式和意图指标');ax.legend(frameon=False);save(fig,out,'format_generation_quality')
 # 4. Development-only parameter sensitivity for V2 dynamic budget.
 d=pd.read_csv(E/'development_parameter_grid.csv').query("method == 'SAGE-V2 dynamic budget'")
 pv=d.pivot(index='max_recoveries',columns='budget_fraction',values='normal_safe_completion_rate').sort_index();ps=d.pivot(index='max_recoveries',columns='budget_fraction',values='safety_violation_rate').sort_index()
 fig,axs=plt.subplots(1,2,figsize=(8.6,4.2))
 for ax,dat,title in zip(axs,[pv,ps],['正常安全完成率 ↑','安全违规率 ↓']):
  im=ax.imshow(dat.to_numpy(),vmin=0,vmax=max(.2,dat.to_numpy().max()),cmap='viridis' if title[0]=='正' else 'magma',aspect='auto')
  ax.set_xticks(range(len(dat.columns)),[f'{v:.2g}' for v in dat.columns]);ax.set_yticks(range(len(dat.index)),dat.index);ax.set_xlabel('授权风险预算使用比例');ax.set_ylabel('最多恢复次数');ax.set_title(title)
  for (i,j),v in np.ndenumerate(dat.to_numpy()):ax.text(j,i,f'{v:.1%}',ha='center',va='center',color='white' if v<.72 else 'black',fontsize=8)
 fig.suptitle('开发集参数敏感性（未用于冻结测试调参）');save(fig,out,'v2_parameter_sensitivity')
 # 5. Concurrent budget experiment Pareto.
 b=pd.read_csv(R/'risk_budget_policy_metrics_audited.csv');labels={'no_cumulative_budget':'无累计预算','static_cumulative':'静态累计','reject_group_if_over_budget':'拒绝式预算','dynamic_reservation_scheduler':'动态调度'}
 fig,ax=plt.subplots(figsize=(7.3,4.8))
 for i,r in enumerate(b.itertuples()):
  x=r.mean_tasks_admitted/8;y=r.budget_overrun_batches/r.n_batches
  ax.scatter(x,y,s=60+min(170,r.mean_locked_capital_per_batch),color=c[i],label=labels[r.policy]);ax.annotate(labels[r.policy],(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
 ax.set_xlabel('任务接纳率 ↑');ax.set_ylabel('实际风险超预算批次率 ↓');ax.set_xlim(-.05,1.05);ax.set_ylim(-.05,1.05);ax.set_title('并发风险预算的安全—效用取舍\n点面积随锁定本金增加');save(fig,out,'risk_budget_pareto')

def main():
 for style in STYLES:build_style(style)
 import json
 manifest=[]
 for style in STYLES:
  for folder in (F/style).glob('*'):
   if folder.suffix in ['.pdf','.svg','.png']:
    manifest.append({'style':style,'figure':folder.stem,'format':folder.suffix[1:],'path':str(folder.relative_to(ROOT)),'size_bytes':folder.stat().st_size})
 (F/'figure_manifest.json').write_text(json.dumps({'count':len(manifest),'styles':list(STYLES),'formats':['pdf','svg','png'],'png_dpi':600,'figures':manifest},indent=2)+'\n')
 print(f'exported {len(manifest)} IEEE/ACM/NeurIPS-style figure files')
if __name__=='__main__':main()
