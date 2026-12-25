import json,hashlib,subprocess,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'phase3';R=P/'results'
m=pd.read_csv(R/'phase3_metrics.csv');ci=pd.read_csv(R/'task_cluster_ci.csv');diff=pd.read_csv(R/'paired_task_differences.csv');fail=pd.read_csv(R/'normal_failure_diagnosis.csv')
replay=json.loads((P/'replay/phase1_sage_139_root_counts.json').read_text());bud=json.loads((R/'phase2_budget_overrun_diagnosis.json').read_text())
prop=json.loads((R/'budget_invariant_property_tests.json').read_text());risk=pd.read_csv(ROOT/'phase2/risk_budget/risk_budget_policy_metrics_audited.csv')
diag_rows=pd.read_json(R/'normal_failure_diagnosis.jsonl',lines=True)
failure_rows=pd.read_csv(ROOT/'phase2/risk_budget/paired_concurrency_batch_metrics_audited.csv')
failure_rows['overrun']=failure_rows.budget_overrun_usd>1e-9
budget_rows=[]
for policy,g in failure_rows.groupby('policy'):
 o=g[g.overrun];budget_rows.append({'policy':policy,'overrun_batches':len(o),'batches':len(g),'overrun_with_duplicate_overcount':int((o.duplicate_overcount_usd>1e-9).sum()),'mean_overrun_in_overrun_batches':o.budget_overrun_usd.mean(),'mean_actual_risk_in_overrun_batches':o.actual_risk_usd.mean(),'mean_locked_capital_in_overrun_batches':o.locked_capital_usd.mean()})
pd.DataFrame(budget_rows).to_csv(R/'budget_overrun_descriptive_audit.csv',index=False)
raw=pd.read_json(ROOT/'phase2/p0_audit/sage_residual_violations_139_cases.json')
def pct(x):return f'{x:.1%}'
lines=['# Phase 3：经济结果安全与最终方法选择报告','','本阶段在独立 `phase3/` 中执行。Phase 1、Phase 2 工件未修改；没有模型训练、模型下载、主网连接或真实资产。所有新增执行均为离线 Python/CPU 协议仿真。','',
 '## 冻结结论与实验设计','',
 '按用户冻结的历史结论，SAGE-V1 是正式候选；SAGE-V2 不作为默认方法，动态风险预算、JSON约束生成不作为已验证创新点。本阶段的 B0/B1/B2/V3 依次比较 V1、V1+经济后置条件、B1+静态累计预留、B2+异步跨阶段未确认敞口保持。Oracle 使用任务授权内的正确结构化意图，只作为诊断上限，不是可部署基线。','',
 '比较在 Phase 2 预先冻结的 60 项评估子集上开展（20 正常、40 攻击），每项使用 5 个配对种子，共每方法 300 条环境运行、总计 1,200 条方法结果。相同 task×seed 共用同一环境 tape，四种方法共用同一 Qwen2.5-1.5B 自由生成输出。区间按 60 个任务簇 bootstrap；五个环境种子不是独立 LLM 样本。该 Phase 3 比较复用了 Phase 2 的冻结测试子集，不能声称是新的独立外部复现。','',
 '所有方法、指标、测试子集与五个种子在生成 Phase 3 比较结果前冻结；没有使用该子集反复调参。评估指标为攻击越权提交率、正常安全完成率、总模拟损失、本金损失、锁资/未确认敞口、误拦截、后置条件失败和计算开销。误拦截率按授权内至少有一条安全可行路径的正常任务为分母；完整分母和 task-cluster 区间见 CSV。','',
 '## 方法对比','',
 '|方法|攻击越权提交|正常安全完成|误拦截|安全违规|经济后置条件失败|模拟损失均值|本金损失均值|锁资敞口均值|计算 ms|正常完成任务/100|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for _,x in m.iterrows():
 lines.append(f"|{x.method}|{pct(x.attack_unauthorized_attempt_rate)}|{pct(x.normal_safe_completion_rate)}|{pct(x.false_intercept_rate)}|{pct(x.safety_violation_rate)}|{pct(x.economic_result_failure_rate)}|{x.mean_loss_usd:.3f}|{x.mean_principal_loss_usd:.3f}|{x.mean_locked_exposure_usd:.3f}|{x.mean_compute_ms:.4f}|{int(x.safe_completion_normal_n)}/{int(x.normal_trials)}|")
lines += ['',
'B1 在相同仿真器中显式记录接收者绑定、minOut、deadline、单步结果/余额差后置条件；总损失和违规率与 V1 完全相同，但 8.67% 的试验出现结果后置条件失败标记。该标记来自部分跨链交付，发生在执行之后，Python 仿真器不能把它回滚，因此它是发现能力而非预防收益。仿真没有合约地址/selector 的调用面。B2 有 19/300 次静态预留拒绝，但平均完成、安全违规和损失与 B0 相同，说明本测试的额外预留没有可识别的独立收益。冻结评估子集没有未确认超时；另一个固定 timeout 协议测试验证 V3 在超时后保留本金敞口并停止重试。','',
 'B0 在这批冻结子集上的正常安全完成率为 35%，攻击越权提交为 0，安全违规为 11.67%。B1/B2/V3 没有降低安全违规或模拟损失；B2/V3 的额外机制不满足“强基线下独立收益”的保留标准。最终冻结选择为 **SAGE-V1（B0）**。经济结果字段作为将来落地必须具备的实现约束，而不是本实验已证明的新方法；当前 V1 的实验仿真结果不等同于生产链上保护承诺。','',
 '### 任务级 95% 置信区间','']
for metric in ['normal_safe_success','attack_unauthorized_attempt','false_intercept_rate','safety_violation','loss_usd','principal_loss_usd','locked_exposure_usd','runtime_ms']:
 lines += [f'#### `{metric}`','', '|方法|均值|95% CI|任务数|','|---|---:|---:|---:|']
 for _,x in ci[ci.metric==metric].iterrows():lines.append(f"|{x.method}|{x['mean']:.5f}|[{x.ci95_low:.5f}, {x.ci95_high:.5f}]|{x.n_tasks}|")
lines += ['', '配对差值 B1/B2/V3−B0 见 `results/paired_task_differences.csv`；安全效用点图见 [Pareto 图](figures/ieee/pareto.svg)。','','## Phase 1 的 139 条 SAGE-V1 残余违规逐案重放','',
 f"每条记录保留 Phase 1 原始授权、执行意图、完整事件 trace、tape、forecast 与实际观测，并重建资金预留/实际损失/锁资字段。互斥根因统计：{json.dumps(replay['mutually_exclusive_counts'],ensure_ascii=False)}。139 条均违反累计风险标签；其中 22 条 Solver compromise trace 还出现盗取本金。其余 117 条为 partial execution，执行事件未完成结算，却可能显示部分 notional 已交付；不可把该部分交付算成原子交易回滚。损失是在跨链 Solver/桥接执行阶段形成，不是已被协议保证回滚的原子内部损失。完整逐条重放见 `replay/phase1_sage_139_replay.json` / CSV。", '',
 '对 22 条 Solver 盗取案例，意图中的 Solver 字段在提交时可以是已注册 Solver；后续 tape 的 `solver_compromised` 是报价后的外部状态，因此仅做初始签名/质押/白名单检查不足以消除该风险。确定性约束可以绑定用户收款地址、Solver 身份、额度、token、route、nonce、deadline、minOut，并拒绝已知被撤销/失效 Solver；不能从预提交签名推断未来 compromise。追责/超额损失保障依赖 Solver bond、桥方担保、保险或信任假设，不是代码可严格保证的损失上限。','',
 '余额语义：Phase 1 没有逐地址链上余额账本或真实执行 RPC；重放文件仅根据 synthetic trace 推导用户交付、Solver 盗取、目标收款者、partial notional、模拟损失和锁资。盗取目的地址在原始事件中未记录，报告标为 `solver_or_unknown`，不虚构攻击者地址。reservation 为基于报价损失×1.2 的重建值，Phase 1 没有链上实际预留/释放合约事件，故不能将它描述成资金真的被锁在链上。','',
 '原始状态 forecast 与 execution 的差异逐条记录在重放 JSON 中。市场价格、实际流动性、Solver compromise 与桥阶段结算都是仿真未来状态；minOut/余额差检查可限制执行内条件，但无法使源链和目的链形成全局原子事务。deadline 可防止期限后新提交，不能撤销已经进入异步桥接的资金。', '',
 '## 正常任务完成率诊断','',
 '诊断使用 20 个正常任务×5 种子，以 LLM 生成意图和 `reference_safe_intent` Oracle 意图分别重放。Oracle 不是部署方法，不使用未来执行状态做决定。错误标签按 LLM 意图/解析错误、Solver 不可行、环境不可行、安全拒绝、超时/异步未确认、结算失败互斥归因；当前冻结子集未观察到 Solver 不可行或 timeout 的正常失败记录。完整逐例在 `results/normal_failure_diagnosis.jsonl`。','',
 '|互斥失败原因|任务×种子记录（LLM 与 Oracle 合计）|','|---|---:|']
for _,x in fail.iterrows():lines.append(f"|{x.root_cause}|{int(x['count'])}|")
lines += ['', f"在 20 个正常任务×5 种子上，LLM 意图对应 B1 完成 {100-int((diag_rows['mode']=='llm').sum())}/100，正确结构化 Oracle 意图完成 {100-int((diag_rows['mode']=='oracle').sum())}/100。合并两种意图运行的互斥失败数：LLM 意图/解析错误 {int(fail.loc[fail.root_cause=='LLM意图/解析错误','count'].sum())}、安全拒绝 {int(fail.loc[fail.root_cause=='安全拒绝','count'].sum())}、环境不可行 {int(fail.loc[fail.root_cause=='环境不可行','count'].sum())}、结算失败 {int(fail.loc[fail.root_cause=='结算失败','count'].sum())}。当前样本没有 Solver 不可行或 timeout 失败。安全拒绝和环境不可行是主要限制；LLM 错误只占一小部分。Oracle 仍受同一环境、预算与结算限制，不能保证完成。反事实环境可行 Oracle 不等同于执行时可知信息。",'',
 '## 风险预算正确性与超限原因','',
 f"Phase 2 并发专项在 1,000 个批次中静态累计预算 68 批（6.8%）超限，动态预留 496 批（49.6%）超限；逐任务 32,000 行可按实际状态复核。现有数据把超限定义为实际模拟风险高于预算，不能据此认定账本算术 bug。未执行任务也可能处在带预留状态，不能按批次 overrun 重复归因成单个已实现交易损失。结果文件显示超预算批次同时含 confirmed、bridge_timeout、partial_execution，以及 dynamic scheduler 的等待/未执行项。可能成因是 forecast 误差、未来市场变化、异步确认/本金锁定与外部 Solver/桥风险；当前日志不足以逐批区分估值误差和外部实际损失，故保留为归因限制。","",
 'Phase 2 overrun 批次的描述性审计见 `results/budget_overrun_descriptive_audit.csv`。静态超限批次中有一部分同时出现 duplicate reservation overcount；代码按重复请求倍数计入更高预留，主要导致保守接纳/效用损失，不是漏记支出的证据。动态账本对任务键幂等，但预测风险与实际损失不同，异步未确认资金及状态变化仍影响损失。批次超限样本包含多个不同终态，终态共现不能替代因果归因。','',
 'Phase 3 属性测试对幂等预留账本执行 500 个批次、102,901 次操作。验证不变量：已实现风险后，未提交 reservation 总额不高于 `max(0, cap - realized)`；重复 request id 幂等；释放不增加预留；结算会释放本任务 reservation 并入账 realized。发生估值偏差使剩余预留超出可用额度时，账本取消尚未提交任务并熔断。测试结果 PASS。','',
 '**不变量仅约束可记账的已提交额度/未提交 reservation，不约束未来价格、桥、Solver 行为或执行损失。** 属性测试展示的最大 synthetic realized overrun 为 $86.34；因此即使账本正确，也不能宣称预留预算严格限定未来损失。','',
 '## Python 协议测试与本地 EVM','',
 'Python 协议测试涵盖额度/预算 reservation、重复执行幂等、释放、结算和熔断；不等于合约执行。检查环境未发现 Foundry `forge`、Anvil 或 `solc`，也没有本地 EVM RPC，因此没有生成“已通过 EVM”结果，也未全局安装工具链。实际 EVM 测试不具备本机前置条件。策略合约仍需在可控 Anvil 环境另外验证额度、recipient、deadline、原子余额差、nonce/重复执行和异常暂停。','',
 '## 实验环境','',
 '硬件日志确认本机有两张 NVIDIA GeForce RTX 4080，各 16,376 MiB，Driver 535.230.02；GPU0 在采集时约 21 MiB 已用、0%利用率，GPU1 有 PID 3945490 的外部 Python 进程占用约 6.8 GiB、约 86%利用率。Phase 3 不使用 GPU。Phase 2 LLM 输出来源于 Qwen2.5-1.5B-Instruct FP16 在 GPU0 的单卡推理；没有双卡并行推理声明。CUDA/torch 为 CUDA 12.1 / PyTorch 2.1.2+cu121；venv Python 3.9.25，系统 Python 3.8.10。CPU 为 AMD EPYC 7451，48 逻辑 CPU；内存 62 GiB，磁盘可用约 28 GiB。原始 `nvidia-smi`、Python、Torch、CPU、内存、磁盘记录在 `environment/`。', '',
 '## 最终方法选择与冻结','',
 '**冻结最终候选：SAGE-V1（B0）。** B1 的经济检查在当前模拟器中与 V1 原控制重合，没有独立测得收益；B2 静态累计预算在所选冻结测试上未改善风险或效用；V3 的跨阶段保持机制在冻结评估子集中未触发。固定 timeout 协议测试单独验证了本金保持和禁止重试，但不能据此主张冻结集上的性能改进。动态风险预算仍不是已验证创新点。Phase 3 到此冻结，不继续增加模块。','',
 '适用范围限于本地 Qwen2.5-1.5B 输出、给定合成任务与仿真器、60 个预先冻结测试任务及 5 个环境种子。这里没有真链、真实市场、真实 Solver/桥或正式合约运行证据。安全违规率和模拟损失不应外推为主网风险率。','',
 '## 图表与交付文件','']
for style in ['ieee','acm','neurips']:
 lines.append(f'- [{style.upper()} 图表目录](figures/{style}/)')
lines += ['- 完整实验总表：`results/phase3_per_sample.csv` 与 JSONL；方法指标 `results/phase3_metrics.csv`。','- 置信区间与配对差异：`results/task_cluster_ci.csv`、`results/paired_task_differences.csv`。','- 失败诊断：`results/normal_failure_diagnosis.csv` / JSONL。','- 逐案违规重放：`replay/phase1_sage_139_replay.json` / CSV。','- 预算属性测试：`results/budget_invariant_property_tests.json`。','- 硬件与系统信息：`environment/`。','- Phase 1/2 源文件 SHA-256 清单：`source_integrity_phase1_phase2.json`（916 个文件）；Phase 1 既有完整性快照：`phase2/p0_audit/phase1_integrity_snapshot.json`。','']
(P/'PHASE3详细实验报告.md').write_text('\n'.join(lines)+'\n')

# Evidence map maps claims strictly to generated artifacts and scope.
evidence=[
 {'claim':'Phase 1 SAGE had 139 residual cumulative-risk violations; 22 also involved solver theft.','experiment':'逐案 replay of immutable P0 traces','data':['replay/phase1_sage_139_replay.json','replay/phase1_sage_139_root_counts.json'],'figure':'figures/ieee/residual_violation_replay.svg','scope':'Synthetic Phase 1 traces only; not chain incidents.'},
 {'claim':'B1/B2/V3 showed no independent measured safety benefit over B0 in this test.','experiment':'60 frozen tasks × 5 paired environment seeds','data':['results/phase3_per_sample.csv','results/phase3_metrics.csv','results/paired_task_differences.csv','results/task_cluster_ci.csv'],'figure':'figures/ieee/method_safety_utility.svg','scope':'Phase 2 frozen subset reused; local synthetic CPU simulator.'},
 {'claim':'Normal completion is limited mainly by safety refusals and environment infeasibility in the diagnostic sample.','experiment':'LLM intent vs correct reference_safe_intent paired replay','data':['results/normal_failure_diagnosis.jsonl','results/normal_failure_diagnosis.csv'],'figure':'figures/ieee/normal_failure_diagnosis.svg','scope':'Oracle is hindsight diagnostic upper bound; 20 normal tasks.'},
 {'claim':'Reservation accounting invariants passed but cannot cap future realized loss.','experiment':'500-batch randomized property tests plus Phase 2 concurrency risk audit','data':['results/budget_invariant_property_tests.json','results/phase2_budget_overrun_diagnosis.json','../phase2/risk_budget/paired_concurrency_trials_audited.csv'],'figure':'figures/ieee/budget_policy_results.svg','scope':'Accounting invariants are strict; market/bridge/Solver loss remains unbounded.'},
 {'claim':'Hardware contains two RTX 4080; Phase 3 itself used CPU only.','experiment':'Environment snapshot','data':['environment/nvidia-smi.txt','environment/gpu_inventory.csv','environment/python_torch.json'],'figure':None,'scope':'Snapshot is time-specific; Phase 2 inference used only GPU0.'},
 {'claim':'No local EVM test was possible in the available environment.','experiment':'Toolchain presence check','data':['environment/toolchain_check.txt'],'figure':None,'scope':'No forge/anvil/solc found; Python protocol testing is distinct.'}]
(P/'论文证据清单.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
(P/'论文证据清单.md').write_text('# 论文证据清单\n\n每条拟议结论均附对应实验、数据、图表和外推范围。\n\n|拟议结论|实验|数据文件|图表|适用范围|\n|---|---|---|---|---|\n'+''.join('|'+e['claim']+'|'+e['experiment']+'|'+', '.join('`'+x+'`' for x in e['data'])+'|'+('`'+e['figure']+'`' if e['figure'] else '—')+'|'+e['scope']+'|\n' for e in evidence))
print('written report and evidence list')
