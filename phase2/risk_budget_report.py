import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sage_defi.common import ROOT

P=ROOT/'phase2/risk_budget';font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'axes.unicode_minus':False,'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none'})
d=pd.read_csv(P/'paired_concurrency_batch_metrics_audited.csv');sens=pd.read_csv(P/'risk_budget_sensitivity_summary_audited.csv')
policies=['no_cumulative_budget','static_cumulative','reject_group_if_over_budget','dynamic_reservation_scheduler']
names={'no_cumulative_budget':'无累计预算','static_cumulative':'静态累计预算','reject_group_if_over_budget':'超预算整组拒绝','dynamic_reservation_scheduler':'动态预留调度'}
ci=[];rng=np.random.default_rng(2026120712)
for metric in ['admitted','actual_risk_usd','budget_overrun_usd','locked_capital_usd']:
    for pol,g in d.groupby('policy'):
        v=g[metric].to_numpy(float);draw=v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1)
        ci.append({'metric':metric,'policy':pol,'estimate':v.mean(),'ci_low':np.quantile(draw,.025),'ci_high':np.quantile(draw,.975),'batch_clusters':len(v)})
pd.DataFrame(ci).to_csv(P/'batch_cluster_confidence_intervals_audited.csv',index=False)
fig,ax=plt.subplots(figsize=(7,5))
for r in pd.read_csv(P/'risk_budget_policy_metrics_audited.csv').itertuples():
    x=r.mean_tasks_admitted/8;y=r.budget_overrun_batches/1000
    ax.scatter(x,y,s=55+min(180,r.mean_locked_capital_per_batch),alpha=.82,label=names[r.policy])
    ax.annotate(names[r.policy],(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
ax.set_xlabel('任务接纳率（越高越好）');ax.set_ylabel('批次超预算率（越低越好）');ax.set_xlim(-.03,1.08);ax.set_ylim(-.05,1.08);ax.grid(alpha=.25);ax.set_title('并发风险预算实验的安全—效用前沿\n点大小随平均锁定本金增加')
fig.tight_layout();fig.savefig(P/'risk_budget_pareto_audited.png',dpi=600,bbox_inches='tight');fig.savefig(P/'risk_budget_pareto_audited.pdf',bbox_inches='tight');fig.savefig(P/'risk_budget_pareto_audited.svg',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.8))
for p,g in sens.groupby('policy'):
    g=g.sort_values('budget_usd');ax.plot(g.budget_usd,g.mean_tasks_admitted/8,'o-',label=names[p]);ax.plot(g.budget_usd,g.overrun_batches/g.n_batches,'--',alpha=.72)
ax.set_xlabel('共享预算上限（合成 USD）');ax.set_ylabel('接纳率 / 超预算批次率');ax.set_ylim(-.03,1.03);ax.grid(alpha=.25);ax.legend(frameon=False,ncol=2);ax.set_title('预算参数敏感性：实线=任务接纳率，虚线=超预算批次率')
fig.tight_layout();fig.savefig(P/'risk_budget_sensitivity_audited.png',dpi=600,bbox_inches='tight');fig.savefig(P/'risk_budget_sensitivity_audited.pdf',bbox_inches='tight');fig.savefig(P/'risk_budget_sensitivity_audited.svg',bbox_inches='tight');plt.close(fig)
base=pd.read_csv(P/'risk_budget_policy_metrics_audited.csv').set_index('policy')
lines=['# Phase 2 并发风险预算专项实验','', '所有批次均为离线 CPU 合成环境，不是链上记录。每个预算策略使用同一组 1,000 个并发批次（5 个配对种子×200批×8个异步任务）。任务包含重复预留请求、异步确认、桥超时和部分执行；总共享风险预算为 6 USD 合成单位。跨策略按同一生成 tape 配对。','', '|策略|平均接纳任务/8|平均实际模拟风险/批|超预算批次|平均锁资/批|重复预留虚增/批|','|---|---:|---:|---:|---:|---:|']
for p in policies:
 r=base.loc[p];lines.append(f"|{names[p]}|{r.mean_tasks_admitted:.3f}|{r.mean_actual_risk_per_batch:.3f}|{int(r.budget_overrun_batches)}/1000 ({r.budget_overrun_batches/10:.1f}%)|{r.mean_locked_capital_per_batch:.2f}|{r.mean_duplicate_overcount:.3f}|")
lines += ['', '95% 区间按批次聚类 bootstrap 计算，见 `batch_cluster_confidence_intervals_audited.csv`；参数敏感性使用同一批次状态，仅改变共享预算上限 3、4.5、6、7.5、9。','', '动态调度比无累计预算平均少接纳 3.66 个任务/批，但平均模拟风险从 12.00 降至 6.18 USD、超预算批次率从 99.9% 降至 49.6%，并通过任务键幂等避免重复预留虚增。相对静态累计预算，动态调度平均多接纳 1.58 个任务/批，但超预算批次率更高（49.6% 对 6.8%）。拒绝式控制在本数据所有组均超预算时拒绝整组，安全风险最低、效用为零。','', '因此，预算对比无预算方案有独立的风险降低效应；但动态调度没有支配静态累计预算，安全—效用存在真实取舍。当前动态账本仍有 496/1000 批次发生合成实际风险超限，证明事前预留不是硬损失保证。不能将该结果表述为动态预算“避免所有风险”，也不能只按完成率选择策略。','', '超时任务的预留在等待期间不释放，且其锁定本金作为未结算风险继续计入。成功/部分终态任务释放预留，但实际已发生损失计入已用预算。重复预留对无预算、静态与整组拒绝策略按非幂等重复请求计入；动态策略用任务ID幂等。超时、部分执行和随机实际损失均由公开生成器及固定种子决定。','', '图：`risk_budget_pareto`、`risk_budget_sensitivity`，各导出 SVG/PDF/600-DPI PNG。']
(P/'风险预算报告_审计版.md').write_text('\n'.join(lines)+'\n')
print('risk report and six figure exports saved')
