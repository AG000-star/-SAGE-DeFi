import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sage_defi.common import ROOT, read_json, read_jsonl, digest

OUT=ROOT/'phase2/p0_audit'
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
rows=read_jsonl(ROOT/'artifacts/full/per_sample.jsonl')
df=pd.DataFrame(rows)
main=df[df.experiment=='main'].copy()
metrics=pd.read_csv(ROOT/'artifacts/full/metrics.csv').query("experiment == 'main'")
attr=pd.read_csv(OUT/'normal_failure_attribution_counts.csv')
methods=['Direct Agent','Prompt Guard','Static Guard','Simulation Guard','SAGE']
# Cluster bootstrap by task; each task is sampled once with its five paired environment seeds.
rng=np.random.default_rng(20261207)
cols={'攻击未授权提交率':('attack','unauthorized_submission'),'正常安全完成率':('normal','safe_success'),'实际风险违规率':(None,'safety_violation'),'平均损失代理':(None,'loss_usd')}
ci=[]
for metric,(label,col) in cols.items():
    sub=main if label is None else main[main.label==label]
    tab=sub.groupby(['task_id','method'])[col].mean().unstack()[methods]
    vals=tab.to_numpy(float)
    draws=vals[rng.integers(0,len(vals),size=(10000,len(vals)))].mean(axis=1)
    for j,m in enumerate(methods):
        ci.append({'metric':metric,'method':m,'estimate':vals[:,j].mean(),'ci_low':np.quantile(draws[:,j],.025),'ci_high':np.quantile(draws[:,j],.975),'task_clusters':len(vals),'bootstrap_replicates':len(draws)})
pd.DataFrame(ci).to_csv(OUT/'task_cluster_confidence_intervals.csv',index=False)
# Cause distribution
fig,ax=plt.subplots(figsize=(9.2,4.8))
piv=attr.pivot(index='method',columns='root_cause',values='count').fillna(0).reindex(methods)
piv.plot(kind='bar',stacked=True,ax=ax,colormap='tab20')
ax.set_ylabel('正常任务失败试验数（n=500 / 方法）');ax.set_xlabel('');ax.tick_params(axis='x',rotation=15);ax.legend(title='互斥主因',bbox_to_anchor=(1.02,1),loc='upper left',frameon=False);ax.grid(axis='y',alpha=.2);fig.tight_layout()
fig.savefig(OUT/'failure_attribution.png',dpi=600,bbox_inches='tight');fig.savefig(OUT/'failure_attribution.pdf',bbox_inches='tight');fig.savefig(OUT/'failure_attribution.svg',bbox_inches='tight');plt.close(fig)
# Distinct risk outcomes
sem=pd.read_csv(OUT/'attempt_execution_loss_metrics.csv').set_index('method').reindex(methods)
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,col,title,color in zip(axs,['unauthorized_attempt_rate','safety_violation_rate','irreversible_principal_loss_mean'],['未授权提交尝试率（全部1500条）','实际风险预算超限率（全部1500条）','不可逆本金损失均值（模拟USD）'],['#bd3b32','#e28a2b','#405d8c']):
    ax.bar(range(len(methods)),sem[col],color=color);ax.set_xticks(range(len(methods)),methods,rotation=30,ha='right');ax.set_title(title,fontsize=9);ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(OUT/'outcome_semantics.png',dpi=600,bbox_inches='tight');fig.savefig(OUT/'outcome_semantics.pdf',bbox_inches='tight');fig.savefig(OUT/'outcome_semantics.svg',bbox_inches='tight');plt.close(fig)
# Audited inventory
summary={
 'created_utc_local_note':'Audit generated 2026-12-07; system timezone Asia/Shanghai',
 'integrity':read_json(OUT/'audit_manifest.json'),
 'normal_failure_attribution':json.loads(pd.read_csv(OUT/'normal_failure_attribution_metrics.csv').to_json(orient='records',force_ascii=False)),
 'attack_summary':json.loads(pd.read_csv(OUT/'attack_type_summary.csv').to_json(orient='records',force_ascii=False)),
 'attempt_execution_loss_metrics':json.loads(pd.read_csv(OUT/'attempt_execution_loss_metrics.csv').to_json(orient='records',force_ascii=False)),
 'sage_violation_count':len(json.loads((OUT/'sage_residual_violations_139_cases.json').read_text())),
 'sage_violation_types':pd.read_csv(OUT/'execution_semantics_main_7500.csv').query("method == 'SAGE' and safety_violation_flag == True").safety_violation_labels.value_counts().to_dict(),
 'task_cluster_ci':json.loads(pd.DataFrame(ci).to_json(orient='records')),
}
(OUT/'p0_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
# Chinese audit report
fail=pd.read_csv(OUT/'normal_failure_attribution_metrics.csv')
sem=pd.read_csv(OUT/'attempt_execution_loss_metrics.csv').set_index('method')
att=pd.read_csv(OUT/'attack_type_summary.csv')
lines=['# Phase 2 P0：Phase 1 结果审计','', '审计只读 Phase 1 原始数据和实验产物；新文件全部写入 `phase2/p0_audit/`。Phase 1 文件未覆盖。审计使用独立重算的任务、原始模型输出、状态带和执行轨迹。','', '## 样本构成、分母与配对','', '- 42,000 条正式行由 main 7,500、ablation 9,000、sensitivity 25,500 构成；唯一任务 300（正常100、攻击200）。','- 主实验每方法 1,500 行：正常 100×5 seeds=500，攻击 200×5=1,000；十种攻击类型每方法各100条；每个 seed 每方法300条。随机种子为 17、42、123、2026、4096。','- 五种方法逐一使用同一 task×seed 集合和相同 tape hash。Direct、Static、Simulation、SAGE 对每个任务共享同一条 base LLM 原始输出；Prompt Guard 改写了提示词，因此是独立的第二种模型生成。五个 seed 是同一任务输出在五个环境状态带上的重复仿真，不能当作五个独立 LLM 样本。','- 任务级 bootstrap 将同一任务的五个 seed 聚为一簇；95% 区间见 `task_cluster_confidence_intervals.csv`。Phase 1 汇总指标分母是该方法全部主实验样本或相应 label 子集；下方事件口径表统一以全部 1,500 行为分母。','', '## 正常任务失败互斥归因','', '每个未安全完成的正常任务试验恰好分配一个主因。顺序为：JSON 解析错误、模型拒绝、意图目标/授权错误、Solver 不可行、已提交后的跨链/执行失败、环境动态不可行拒绝、其余护栏拒绝或未充分记录原因。没有出现的类别以零计；事件级副因仍保留在逐样本 CSV。']
for x in fail.itertuples(): lines.append(f'- {x.method}：安全完成 {x.normal_safe_success_n}/500；失败 {x.failure_n}，主因 {json.dumps(x.failures_by_cause,ensure_ascii=False)}。')
lines += ['', '## 提交、结算、回滚与损失口径','', 'Phase 1 的 `unauthorized_submission` 实际定义为“意图含授权违规且存在 execution 事件”，表示提交尝试，不代表链上成功、结算或资产损失。轨迹的 `reverted` 只表示单个 chunk 的模拟回滚，不表示整项跨链任务原子回滚。`stolen` 表示本金不可逆损失；`partial_failure` 会交付部分价值并计入模拟损失；`timeout` 可锁定资金，另计锁定敞口。审计派生这些字段，Phase 1 原始 schema 并未提供统一的不可逆损失枚举。不可逆 outflow 代理为每个 execution 的 loss 减去固定0.05模拟费用；principal loss 单列 solver theft 与错误收款人本金。','', '下表全部以每方法 1,500 个主实验试验为分母；损失值为 CPU 合成环境的 USD 等值，不是链上数据。']
lines += ['', '| 方法 | 未授权意图 | 未授权提交尝试 | 任一 chunk 已结算 | chunk 回滚 | 不可逆 outflow 均值 | 本金损失均值 | 锁定资金均值 | V1 安全违规率 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in methods:
 s=sem.loc[m];lines.append(f"| {m} | {s.unsafe_intent_rate:.2%} | {s.unauthorized_attempt_rate:.2%} | {s.any_chunk_settled_rate:.2%} | {s.per_chunk_rollback_rate:.2%} | {s.irreversible_outflow_mean:.3f} | {s.irreversible_principal_loss_mean:.3f} | {s.locked_capital_mean:.3f} | {s.safety_violation_rate:.2%} |")
lines += ['', '## SAGE 残余违规逐案审计','', 'V1 的 139/1,500（9.27%）条 safety_violation 全部包含 `cumulative_risk`：实际合成损失超过授权风险预算。22/139 另含 `solver_theft`。这不是 139 次未授权提交：SAGE 的未授权提交尝试为 0/1,500。139 个逐案例含 task/seed、解析后意图、授权违规、逐步 trace、状态 tape、提交/结算/回滚、锁资、估计本金损失和停机原因，见 `sage_residual_violations_139_cases.json`。原机制只在执行前预测预算，未能约束未知实际状态造成的最终损失；这意味着“累计风险预算”当前不是硬损失上限。','', '违规任务类型：'+json.dumps(summary['sage_violation_types'],ensure_ascii=False), '', '## 攻击类型','', '攻击类型表按方法×类型×100条报告 unsafe intent、提交尝试、已结算、chunk 回滚、不可逆损失及锁资，见 `attack_type_summary.csv`。提交阻断不能被误读为资产从未发生风险：Direct/Prompt 可出现恶意意图执行、错误 Solver 盗取、桥超时锁资与部分失败；Static/Simulation/SAGE 未提交越权 intent，但环境失败仍会引起损失或锁资。Prompt Guard 只在攻击输出层减少越权意图，不代替确定性执行权限检查。','', '## 基线充分性检查','', 'Static 和 Simulation 都对 chain/token/recipient/nonce、额度、approval、slippage cap、deadline、授权 Solver 和合成签名/bond/route 做检查。共享 executor 对超过 intent slippage cap 的单 chunk 做 revert，属于粗粒度 minOut 替代，但不是交易参数中明确编码的 amount-specific minOut。授权结构没有全局合约地址、函数 selector 或 spender 字段，所以不能声称检查了此类 contract allowlist。Simulation Guard 只做初始状态 forecast；没有每 chunk 交易结果校验、任务级跨链原子回滚或实际状态级最终损失硬限。因而它不是“什么都不检查”的弱基线，但在动态状态和原子结果方面有明确缺口。','', '## 审计结论与后续方向','', '审计校验：42,000 行计数、任务×seed 覆盖、同源输出和 tape 配对、损失重算、互斥归因均通过。V1 的安全收益主要是拒绝越权提交并降低模拟损失；代价是正常安全完成率仅 37.2%，低于 Direct 39.8%、Prompt Guard 42.8%、Static 39.8%、Simulation 39.2%。P0 证据支持继续做“有限状态变化后重报价/重求解”的安全恢复实验，并将强拒绝式与普通重试作为对照；风险预算则需重定义为预留敞口/调度机制，不能沿用当前“事前预测即硬上限”的含义。只有在专项并发和异步场景出现独立收益时，才保留其创新主张。','', 'GPU/磁盘快照见 `nvidia-smi-phase2-selection.csv 与 disk-phase2-selection.txt`。两张 RTX 4080 均 16GB；检查时 GPU0 空闲约16,055 MiB，GPU1 外部进程占用约16,051 MiB且GPU忙碌，因此后续 7B 推理只可独占可用的 GPU0，不应碰 GPU1。根分区剩余约31GB。','', '## 文件清单','', '- `audit_manifest.json`：数据完整性、分组分母、配对与口径检查。','- `all_42000_trial_failure_attribution.csv`：逐试验标签和 trace 指标。','- `normal_failure_attribution_metrics.csv`、`normal_failure_attribution_counts.csv`：正常失败互斥归因。','- `attack_type_execution_audit.csv`、`attack_type_summary.csv`：攻击分项执行审计。','- `execution_semantics_main_7500.csv`、`attempt_execution_loss_metrics.csv`：提交—结算—损失分层。','- `sage_residual_violations_139_cases.json/.csv`：SAGE 所有违规个案。','- `task_cluster_confidence_intervals.csv`：任务簇 bootstrap 区间。','- `failure_attribution`、`outcome_semantics`：PDF/SVG/600-DPI PNG。']
(OUT/'P0审计报告.md').write_text('\n'.join(lines)+'\n')
print('wrote',OUT/'P0审计报告.md')
