# SAGE-DeFi · 跨链交易的状态感知安全护栏

从报价到结算，跨链交易可能经历多次状态变化。SAGE 在每个分块提交前重新检查授权、求解器状态、流动性和剩余风险预算。这里可以用同一批模型输出和同一组市场情景，比较五种执行策略。

![SAGE 从意图解析到分阶段执行的流程](docs/02_pipeline.svg)

## 快速复现

在 Python 3.10–3.12 环境中运行以下命令。离线回放使用Qwen2.5-1.5B-Instruct 在合成任务上的结构化决策，安装依赖后只需 CPU。

```bash
git clone https://github.com/AG000-star/-SAGE-DeFi.git SAGE-DeFi
cd SAGE-DeFi
python -m pip install -r requirements.txt
python reproduce.py --grid --budget
```

程序先按固定种子生成两组模拟任务，再用三份 CSV 还原各次决策，随后运行协议测试、三阶段仿真、开发集参数搜索和并发预算实验。每次运行都在 `runs/replay-*/` 中生成独立目录。打开其中的 `replay.log` 可查看测试和逐项统计。遇到数值差异时，程序会报告对应的表和列。机器耗时单独保留，不参与一致性判断。

| 命令 | 用途 |
| --- | --- |
| `python reproduce.py --prepare-only` | 生成任务、划分数据集并还原结构化决策 |
| `python reproduce.py` | 复现主实验、消融、敏感性分析、三种输出格式、跨阶段账本和失败归因 |
| `python reproduce.py --grid --budget` | 追加 12 组开发集参数及 5 个预算水平的并发仿真 |
| `python draw_figures.py` | 根据归档结果生成 15 幅图，输出到 `figures/`，每幅提供 PDF、SVG 和 PNG |

## 主实验结果

300 项任务包含 200 项攻击任务和 100 项正常任务。每项任务在 5 组环境种子下执行，每种方法共得到 1,500 条记录。越权提交率按 1,000 次攻击试验计算，正常安全完成率按 500 次正常试验计算，综合违规率按全部 1,500 次试验计算。表中损失来自合成交易仿真，单位为美元。

| 执行策略 | 越权提交率 | 正常安全完成率 | 综合违规率 | 平均模拟损失 |
| --- | ---: | ---: | ---: | ---: |
| Direct Agent | 53.00% | 39.80% | 59.07% | 32.919 |
| Prompt Guard | 18.50% | 42.80% | 42.80% | 24.549 |
| Static Guard | 0.00% | 39.80% | 20.40% | 12.692 |
| Simulation Guard | 0.00% | 39.20% | 18.27% | 12.459 |
| **SAGE** | **0.00%** | **37.20%** | **9.27%** | **2.759** |

与 Simulation Guard 相比，SAGE 的违规次数从 274 次降至 139 次，正常任务安全完成次数从 196 次降至 186 次。剩余 139 次违规中，117 次涉及部分执行，22 次涉及模拟求解器窃取。越权提交衡量发起执行时的授权情况，综合违规还计入后续执行风险。

[查看原始计数](results/main_results_recomputed.csv) · [查看全部主实验、消融与参数结果](results/tables/phase1_full/full/metrics.csv)

![主实验中五种执行策略的结果](docs/07_main_results.svg)

## 从论文定位到实现

| 实验 | 入口 | 对应结果 |
| --- | --- | --- |
| 意图授权、求解器准入、逐块复核 | [意图解析](sage_defi/intent.py)、[执行护栏](sage_defi/guards.py)、[环境模拟](sage_defi/simulator.py) | [五种方法的分组统计](results/tables/phase1_full/full/metrics_stratified.csv) |
| 第一阶段主对照、消融与参数敏感性 | [统一评估](sage_defi/evaluate.py)、[独立判定](sage_defi/oracle.py) | [按种子统计](results/tables/phase1_full/full/metrics_by_seed.csv) |
| 第二阶段三种输出格式和恢复策略 | [策略实现](phase2/sage_v2.py)、[配对评估](phase2/evaluate.py) | [冻结测试集](results/tables/phase2_frozen/metrics_frozen_test_all_formats.csv) |
| 并发交易的风险预留与实际损失 | [并发仿真](phase2/risk_budget_experiment.py) | [各策略预算表现](results/tables/phase2_budget/risk_budget_policy_metrics_audited.csv) |
| 第三阶段跨阶段账本及超时处理 | [账本评估](phase3/run_phase3.py)、[超时测试](phase3/test_protocol.py)、[预留测试](phase3/test_budget_invariants.py) | [任务级置信区间](results/tables/phase3/task_cluster_ci.csv) |
| 139 次违规的逐案归因 | [第一阶段审计](phase2/p0_audit/audit.py)、[轨迹回放](phase3/audit_residuals.py) | 运行目录中的 `phase3/replay/phase1_sage_139_replay.csv` |

第一阶段生成 42,000 条记录，其中主对照 7,500 条、消融 9,000 条、参数扫描 25,500 条。复现后可在运行目录的 `artifacts/full/per_sample.jsonl` 中逐条查看执行轨迹。环境种子为 17、42、123、2026 和 4096。置信区间按任务重采样，同一任务的五次环境回放保持在一起。

第二阶段在开发集上比较最大恢复次数和预算比例，再对冻结测试集中的 60 项任务进行配对评估。第三阶段使用其中的自由生成输出，比较四种执行策略，共 1,200 条记录。超时测试检查未确认本金是否继续占用预算，以及执行器是否停止重复提交。

## 实验环境与数据来源

原实验平台配有两张 RTX 4080，每张显存 16 GB。第一阶段用 GPU 1，第二阶段用 GPU 0，均为单卡 FP16 推理。第三阶段在 CPU 上复用冻结输出。全部交易在本地合成环境中执行。

- [实验配置](configs/experiment.json)记录生成种子、方法、默认阈值和扫描范围。[回放数据](inputs/)包含第一阶段、开发集和冻结测试集的结构化决策。每条记录以模拟任务的参考意图为基础，按 `route_fields` 从候选路线取值，再填入金额、分块数、求解器和授权额度。每条还原结果均已与原始解析结果比对。
- [第一阶段推理](sage_defi/inference.py)和[第二阶段推理](phase2/inference.py)保留原实验的硬件检查。重新推理需要另行准备本地模型权重、匹配的 PyTorch 和[推理依赖](requirements-inference.txt)。离线回放使用结构化决策。原始提示词日志、模型回复、模型权重及服务器日志均留在仓库之外。
- `results/` 保存论文归档的参考表，`runs/` 保存本次生成的数据。绘图脚本读取参考表，回放脚本独立计算并对照参考表。
