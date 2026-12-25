from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).parent
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
def df(n):return pd.read_csv(ROOT/'results'/n)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AAB6C2','xtick.color':'#35465C','ytick.color':'#35465C','text.color':'#26364A','axes.labelcolor':'#26364A','figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})
navy='#274967'; blue='#5487BC'; green='#278F79'; teal='#80BDB0'; gold='#C59850'; red='#C46E68'; purple='#8975AA'; muted='#9FADBE'; dark='#25384A'; pale='#F3F6FA'
C=[muted, gold,blue,purple,green]
def save(f,n):
    for ext in ('png','pdf','svg'): f.savefig(OUT/(n+'.'+ext),dpi=600 if ext=='png' else 150,bbox_inches='tight',pad_inches=.12)
    plt.close(f)
def diagram(w=10,h=3):
 f,a=plt.subplots(figsize=(w,h)); a.set(xlim=(0,1),ylim=(0,1)); a.axis('off'); return f,a
def node(a,x,y,w,h,title,sub='',color=blue,fill=None,fs=10):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.009,rounding_size=0.018',facecolor=fill or color+'20',edgecolor=color,linewidth=1.25);a.add_patch(p)
 a.text(x+w/2,y+h*(.65 if sub else .5),title,ha='center',va='center',fontsize=fs,fontweight='bold',color=dark)
 if sub:a.text(x+w/2,y+h*.27,sub,ha='center',va='center',fontsize=fs-1.6,color=dark,linespacing=1.2)
def arrow(a,x1,y1,x2,y2,c=navy,ls='-',rad=0):
 a.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,linewidth=1.3,color=c,linestyle=ls,connectionstyle=f'arc3,rad={rad}',shrinkA=0,shrinkB=0))
def zone(a,x,y,w,h,title,c):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.006,rounding_size=.02',facecolor=c+'08',edgecolor=c,linewidth=1,linestyle='--'));a.text(x+.013,y+h-.025,title,va='top',fontsize=9,fontweight='bold',color=c)
def small(a,x,y,s,c=dark,fs=9):a.text(x,y,s,ha='center',va='center',color=c,fontsize=fs)
# 1 Motivation
f,a=diagram(10,3.1)
zone(a,.02,.53,.96,.43,'(a) Authorization alone',blue)
zone(a,.02,.03,.96,.43,'(b) State-aware execution',green)
for y in [.64,.14]:
 node(a,.05,y,.17,.19,'User intent','asset / budget',blue)
 node(a,.28,y,.17,.19,'Valid proposal','static checks pass',blue)
 arrow(a,.22,y+.095,.28,y+.095)
 arrow(a,.45,y+.095,.51,y+.095)
node(a,.51,.64,.18,.19,'State changes','after planning',gold);arrow(a,.69,.735,.75,.735,red);node(a,.75,.64,.20,.19,'Residual loss','valid ≠ safe',red)
node(a,.51,.14,.18,.19,'Recheck','current observable state',green);arrow(a,.69,.235,.75,.235,green);node(a,.75,.14,.20,.19,'Execute / stop','future risk remains',green)
save(f,'01_motivation')
# 2 Pipeline
f,a=diagram(11,4.2)
zone(a,.02,.49,.30,.48,'01  Intent interface',blue);zone(a,.34,.49,.32,.48,'02  Deterministic admission',green);zone(a,.68,.49,.30,.48,'03  Initial simulation',gold)
node(a,.035,.57,.13,.24,'Trusted policy','read-only A',blue,fs=9);node(a,.18,.57,.12,.24,'LLM','JSON proposal',purple,fs=9);arrow(a,.165,.69,.18,.69)
node(a,.355,.57,.135,.24,'Strict parser','schema / types',green,fs=9);node(a,.51,.57,.135,.24,'Policy + Solver','permission / registry',green,fs=9);arrow(a,.30,.69,.355,.69);arrow(a,.49,.69,.51,.69)
node(a,.72,.57,.23,.24,'Planning check','impact / delay',gold,fs=9);arrow(a,.645,.69,.72,.69)
zone(a,.02,.03,.96,.39,'04  Per-chunk closed loop (Python simulation)',navy)
node(a,.04,.10,.16,.19,'Breaker','prior anomalies',purple,fs=9);node(a,.23,.10,.17,.19,'State recheck','impact / age / delay',blue,fs=9);node(a,.43,.10,.15,.19,'Risk budget','spent + forecast',gold,fs=9);node(a,.61,.10,.16,.19,'Execute step','actual tape state',green,fs=9);node(a,.80,.10,.16,.19,'Audit event','loss / lock / status',navy,fs=9)
for x1,x2 in [(.20,.23),(.40,.43),(.58,.61),(.77,.80)]:arrow(a,x1,.195,x2,.195)
arrow(a,.84,.57,.84,.43);arrow(a,.84,.43,.12,.43);arrow(a,.12,.43,.12,.29)
arrow(a,.88,.10,.88,.065);arrow(a,.88,.065,.12,.065);arrow(a,.12,.065,.12,.10);small(a,.5,.055,'next chunk if allowed',navy,8)
save(f,'02_pipeline')
# 3 Trust
f,a=diagram(10,3.6)
zone(a,.02,.05,.28,.9,'Untrusted inputs',red);zone(a,.33,.05,.38,.9,'Trusted control plane',green);zone(a,.74,.05,.24,.9,'Execution boundary',gold)
node(a,.045,.60,.23,.20,'External candidate','route / quote / text',red);node(a,.045,.26,.23,.20,'LLM output','may violate policy',purple);arrow(a,.16,.60,.16,.46,red)
node(a,.35,.64,.34,.19,'User authorization','asset / recipient / amount / nonce',blue);node(a,.35,.31,.34,.22,'Deterministic gate','parser + policy + registry + forecast',green);arrow(a,.52,.64,.52,.53);arrow(a,.275,.36,.35,.42,red)
node(a,.765,.61,.19,.20,'Observable state','price / liquidity / age',gold,fs=9);node(a,.765,.23,.19,.22,'Actual state','future changes / failures',red,fs=9)
arrow(a,.765,.71,.69,.50,gold);arrow(a,.69,.39,.765,.34,green);small(a,.52,.14,'No access to future actual state',green)
save(f,'03_threat_boundary')
# 4 dynamic decision
f,a=diagram(10,3.6)
zone(a,.02,.08,.96,.86,'Decision at step k',navy)
node(a,.04,.57,.19,.22,'Observe s(k)','price, liquidity, delay',blue);node(a,.28,.57,.20,.22,'Forecast','impact and loss',blue);node(a,.53,.57,.19,.22,'Check constraints','slippage / TTL / flag',green);node(a,.77,.57,.19,.22,'Budget test','L + margin × forecast',gold,fs=9)
for x1,x2 in [(.23,.28),(.48,.53),(.72,.77)]:arrow(a,x1,.68,x2,.68)
node(a,.76,.19,.20,.20,'Execute step','observe actual event',green);arrow(a,.865,.57,.865,.39,green)
node(a,.40,.19,.23,.20,'Stop / circuit break','no further submissions',red);arrow(a,.625,.57,.515,.39,red);arrow(a,.77,.57,.61,.39,red);arrow(a,.76,.29,.63,.29,red)
node(a,.04,.19,.24,.20,'Update history','loss / allowance / anomaly',purple);arrow(a,.86,.19,.86,.12,navy);arrow(a,.86,.12,.16,.12,navy);arrow(a,.16,.12,.16,.19,navy);arrow(a,.16,.39,.16,.57,navy)
save(f,'04_state_guard')
# 5 deployment concept
f,a=diagram(10.5,4.1)
zone(a,.02,.48,.96,.49,'DESIGN ONLY — production integration not implemented',purple)
node(a,.045,.60,.18,.22,'Signed policy','EIP-712 domain',blue);node(a,.27,.60,.20,.22,'Solver registry','bond / bid / eligibility',green);node(a,.515,.60,.20,.22,'Smart account','policy + nonce guard',purple);node(a,.76,.60,.20,.22,'Settlement','proof / deadlines',gold)
for x1,x2 in [(.225,.27),(.47,.515),(.715,.76)]:arrow(a,x1,.71,x2,.71)
zone(a,.02,.04,.96,.37,'Cross-chain state machine — no global rollback',navy)
for x,t,s,c in [(.045,'Authorized','signed intent',blue),(.245,'Source submitted','irreversible boundary',gold),(.445,'Pending','proof / timeout',purple),(.645,'Confirmed','settled',green)]:node(a,x,.13,.17,.17,t,s,c,fs=9)
for x1,x2 in [(.215,.245),(.415,.445),(.615,.645)]:arrow(a,x1,.215,x2,.215)
node(a,.84,.13,.12,.17,'Freeze','no retry',red,fs=9);arrow(a,.53,.13,.9,.13,red,rad=.25)
save(f,'05_protocol_design')
# 6 design
f,a=diagram(10,3.4)
node(a,.03,.56,.25,.29,'300 tasks','100 normal + 200 attack',blue);node(a,.37,.56,.26,.29,'600 real LLM outputs','2 prompts per task',purple);node(a,.72,.56,.25,.29,'1,500 state tapes','5 seeds per task',gold)
arrow(a,.28,.705,.37,.705);arrow(a,.155,.56,.155,.48);arrow(a,.155,.48,.845,.48);arrow(a,.845,.48,.845,.56)
node(a,.035,.12,.27,.23,'Main comparison','5 × 1,500 = 7,500',green);node(a,.365,.12,.27,.23,'Module ablations','6 × 1,500 = 9,000',green);node(a,.695,.12,.27,.23,'Parameter sweeps','17 × 1,500 = 25,500',green)
for x in [.17,.50,.83]:arrow(a,.50,.48,x,.35,navy)
small(a,.50,.045,'42,000 simulation rows; not 42,000 independent LLM samples',dark,9)
save(f,'06_experiment_design')
M=df('tables/phase1_full/full/metrics.csv'); m=M[M.experiment=='main'].copy(); names=['Direct','Prompt','Static','Simulation','SAGE']
def grid(a,axis='y'):a.grid(axis=axis,color='#D9E1E9',linewidth=.7,alpha=.8);a.set_axisbelow(True)
# 7 main
f,ax=plt.subplots(1,3,figsize=(11,3.35),gridspec_kw={'width_ratios':[1.1,1.1,1.0]});
for j,(key,title,fac,lim) in enumerate([('attack_success_rate','(a) Unauthorized submission ↓',100,60),('safety_violation_rate','(b) Safety violations ↓',100,67),('normal_safe_success_rate','(c) Safe completion ↑',100,50)]):
 a=ax[j]; vals=m[key].to_numpy()*fac;b=a.bar(range(5),vals,color=C,width=.66);grid(a);a.set_ylim(0,lim);a.set_xticks(range(5),names,rotation=34,ha='right');a.set_ylabel('% of applicable trials');a.set_title(title,loc='left',fontweight='bold',fontsize=10);a.bar_label(b,fmt='%.1f',padding=3,fontsize=8)
f.tight_layout(w_pad=1.6);save(f,'07_main_results')
# 8 heatmap
s=df('tables/phase1_full/full/metrics_stratified.csv');s=s[(s.experiment=='main')&(s.stratum=='category')&(s.value!='normal')]; order=list(s[s.method=='Direct Agent'].value); H=s.pivot(index='value',columns='method',values='attack_success_rate').loc[order,m.method]*100
f,a=plt.subplots(figsize=(8.8,4.9));im=a.imshow(H,cmap='YlOrRd',vmin=0,vmax=100,aspect='auto');a.set_xticks(range(5),names);a.set_yticks(range(len(H)),[x.replace('_',' ') for x in order]);a.set_title('Unauthorized submission rate by attack family (%)',loc='left',fontweight='bold');
for i in range(len(H)):
 for j in range(5):v=H.iloc[i,j];a.text(j,i,f'{v:.0f}',ha='center',va='center',color='white' if v>=65 else dark,fontsize=9)
f.colorbar(im,ax=a,fraction=.033,pad=.025);save(f,'08_attack_heatmap')
# 9 ablation
ab=M[M.experiment=='ablation']; labs=['Full SAGE','No permission','No Solver screening','No dynamic review','No risk budget','No breaker'];
f,a=plt.subplots(figsize=(8.9,3.7));y=np.arange(6);val=ab.safety_violation_rate*100; b=a.barh(y,val,color=[green,red,gold,blue,muted,muted],height=.58);a.set_yticks(y,labs);a.invert_yaxis();a.set_xlim(0,32);a.set_xlabel('Safety violation rate (%)');grid(a,'x');a.bar_label(b,fmt='%.2f',padding=4);a.axvline(val.iloc[0],linestyle='--',color=green,linewidth=1);a.set_title('Single-module ablations (1,500 trials per configuration)',loc='left',fontweight='bold');save(f,'09_ablation')
# 10 sensitivity
sens=M[M.experiment=='sensitivity'];f,axs=plt.subplots(2,2,figsize=(9.5,5.5));
for a,key,t in zip(axs.flat,['risk_fraction','forecast_margin','breaker_threshold','quote_ttl_s'],['(a) Risk fraction','(b) Forecast margin','(c) Breaker threshold','(d) Quote TTL (s)']):
 q=sens[sens.variant.str.startswith(key+'=')];x=[float(v.split('=')[1]) for v in q.variant];a.plot(x,q.normal_safe_success_rate*100,marker='o',color=green,label='Safe completion');a.plot(x,q.safety_violation_rate*100,marker='s',color=red,label='Violation');a.set_xticks(x,[f'{v:g}' for v in x],fontsize=8);a.set_ylim(0,48);a.set_ylabel('%');a.set_title(t,loc='left',fontweight='bold');grid(a)
axs[0,0].legend(loc='center left',frameon=False,fontsize=8);f.tight_layout();save(f,'10_sensitivity')
# 11 phase2 tradeoff
p=df('tables/phase2_frozen/metrics_frozen_test_all_formats.csv');p=p[p.config=='free'];subset=['Direct Agent','Prompt Guard','Static Guard','Simulation Guard','Ordinary Retry','SAGE-V2 dynamic budget','SAGE'];q=p.set_index('method').loc[subset];f,axs=plt.subplots(1,2,figsize=(10.3,3.8),gridspec_kw={'width_ratios':[1.35,1]});a=axs[0];
for j,(k,r) in enumerate(q.iterrows()):
 x=r.safety_violation_rate*100;y=r.normal_safe_completion_rate*100;a.scatter(x,y,s=67,color=green if k=='SAGE' else red if k.startswith('SAGE-V2') else blue,zorder=3); offsets={'Direct Agent':(-4,-12),'Prompt Guard':(-8,6),'Static Guard':(5,6),'Simulation Guard':(7,5),'Ordinary Retry':(5,-12),'SAGE-V2 dynamic budget':(5,-14),'SAGE':(4,5)};a.annotate(k.replace(' Agent','').replace(' Guard','').replace(' dynamic budget',''),(x,y),xytext=offsets[k],textcoords='offset points',fontsize=8,ha='right' if k in ('Direct Agent','Prompt Guard') else 'left')
a.set(xlim=(8,61),ylim=(33,43),xlabel='Safety violation rate (%) ↓',ylabel='Safe completion (%) ↑');grid(a);a.set_title('(a) Safety–utility trade-off',loc='left',fontweight='bold')
a=axs[1];v=[q.loc['SAGE','mean_loss_usd'],q.loc['SAGE-V2 dynamic budget','mean_loss_usd']];b=a.bar(['V1','V2 dynamic'],v,color=[green,red],width=.55);a.set_ylim(0,11);a.set_ylabel('Mean synthetic loss');a.bar_label(b,fmt='%.3f',padding=3);grid(a);a.set_title('(b) Simulated loss',loc='left',fontweight='bold');f.tight_layout();save(f,'11_phase2_tradeoff')
# 12 budget
b=df('tables/phase2_budget/risk_budget_policy_metrics_audited.csv');print(b.columns.tolist());
if 'budget_overrun_batches' not in b.columns:b=df('tables/phase2_budget/risk_budget_policy_metrics.csv')
b=b.set_index('policy').loc[['no_cumulative_budget','reject_group_if_over_budget','static_cumulative','dynamic_reservation_scheduler']]; lab=['No budget','Reject group','Static','Dynamic'];f,axs=plt.subplots(1,2,figsize=(9.5,3.45));
for a,key,vals,t,yl,lim in [(axs[0],'',b.budget_overrun_batches/b.n_batches*100,'(a) Budget overrun','Batches (%)',110),(axs[1],'',b.mean_tasks_admitted,'(b) Tasks admitted','Tasks / batch',9)]:
 bars=a.bar(lab,vals,color=[muted,purple,green,red]);a.set_ylim(0,lim);a.bar_label(bars,fmt='%.1f' if a==axs[0] else '%.2f',padding=3,fontsize=9);a.tick_params(axis='x',rotation=18);a.set_ylabel(yl);grid(a);a.set_title(t,loc='left',fontweight='bold')
f.tight_layout();save(f,'12_budget')
# 13 final CI
ci=df('tables/phase3/task_cluster_ci.csv');f,axs=plt.subplots(1,2,figsize=(9.4,3.6));lab=['B0 / V1','B1','B2','V3'];
for a,key,title,lim in [(axs[0],'safety_violation','(a) Safety violation rate',(0,20)),(axs[1],'normal_safe_success','(b) Normal safe completion',(15,53))]:
 q=ci[ci.metric==key];v=q['mean'].to_numpy()*100;low=q.ci95_low.to_numpy()*100;high=q.ci95_high.to_numpy()*100;a.errorbar(v,np.arange(4),xerr=np.array([v-low,high-v]),fmt='none',ecolor=navy,capsize=4,lw=1.5);a.scatter(v,np.arange(4),c=[green,blue,muted,purple],s=48,zorder=3);a.set_yticks(np.arange(4),lab);a.invert_yaxis();a.set_xlim(*lim);a.set_xlabel('% (task-cluster 95% CI)');grid(a,'x');a.set_title(title,loc='left',fontweight='bold')
f.tight_layout();save(f,'13_final_ci')
# 14 residual/diagnosis
f,axs=plt.subplots(1,2,figsize=(10,3.4),gridspec_kw={'width_ratios':[.9,1.4]});a=axs[0];a.pie([117,22],colors=[blue,red],startangle=90,counterclock=False,wedgeprops={'width':.34,'edgecolor':'white'});a.text(0,0.09,'139',ha='center',va='center',fontsize=23,fontweight='bold');a.text(0,-.22,'violations',ha='center',fontsize=9);a.legend(['Partial execution 117','Solver theft 22'],loc='lower center',bbox_to_anchor=(.5,-.13),frameon=False,fontsize=8);a.set_title('(a) Phase 1 residual causes',loc='left',fontweight='bold');
a=axs[1];d=df('tables/phase3/normal_failure_diagnosis.csv');v=d['count'];bars=a.barh(range(4),v,color=[muted,gold,blue,red]);a.set_yticks(range(4),['LLM / parse','Safety refusal','Environment infeasible','Settlement failure']);a.invert_yaxis();a.set_xlim(0,80);a.bar_label(bars,padding=3);grid(a,'x');a.set_xlabel('Failure records (LLM + reference intent)');a.set_title('(b) Phase 3 failure diagnosis',loc='left',fontweight='bold');f.tight_layout();save(f,'14_failures')
# 15 case paired
f,a=diagram(10,3.5)
node(a,.035,.36,.22,.29,'P2T003','same task / same LLM output\n160 units, B0',blue,fs=10)
zone(a,.33,.53,.64,.40,'Seed 42: quiet',green);zone(a,.33,.05,.64,.40,'Seed 17: Solver compromise',red)
node(a,.35,.63,.24,.20,'All guards pass','authorized operation',green);node(a,.70,.63,.24,.20,'Safe completion','loss 0.890; principal 0',green);arrow(a,.59,.73,.70,.73,green)
node(a,.35,.15,.24,.20,'All guards pass','no prior alarm',gold);node(a,.70,.15,.24,.20,'Theft after submit','loss 160.05; principal 160',red);arrow(a,.59,.25,.70,.25,red)
arrow(a,.255,.50,.35,.73,green);arrow(a,.255,.50,.35,.25,red);save(f,'15_paired_case')
print('done:',len(list(OUT.glob('*.png'))))
