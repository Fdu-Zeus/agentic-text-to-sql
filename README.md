# Agentic Text-to-SQL · 执行反馈与多轮纠错

[项目页](https://fdu-zeus.github.io/projects/text-to-sql/) · [奖励函数](src/sql_reward.py) · [实验配置](configs/training_profile.json) · [原始汇总](results/completed/sql_r0_r1_r2_final.csv) · [训练说明](docs/REPRODUCING.md)

一个 SQL Agent 有三次机会。第一条查询已经能跑通，它还值得再试一次吗？

在 Spider dev 固定抽取的 500 道题中，加入可执行奖励的 R1 首轮答对 **300** 题。余下的 200 题里，它继续尝试了 111 题，改对 22 题，没有把已答对的题改错，最终答对 **322** 题。再加入轮次成本的 R2 只对 18 道首轮错误题继续尝试，改对 1 题。

## 三种奖励的表现

使用 Qwen2.5-Coder-1.5B-Instruct，各进行 120 步全参数 GRPO 训练。三组使用同一道题集，覆盖 20 个数据库，每题最多生成 3 条候选 SQL。

| 奖励 | 首轮答对 | 错 → 对 | 对 → 错 | 最终答对 | 执行准确率 | 可执行率 | 平均轮数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R0 结果 | 302 | 21 | 6 | 317 | 63.4% | 82.2% | 1.602 |
| R1 加可执行奖励 | 300 | 22 | 0 | **322** | **64.4%** | **87.6%** | 1.360 |
| R2 再扣轮次成本 | 310 | 1 | 0 | 311 | 62.2% | 84.2% | **1.044** |

**同一模型内的纠错**与**不同奖励间的比较**回答两个问题。R1 的首轮与最终结果相差 22 题，即 4.4 个百分点。跨组逐题比较时，R1 答对而 R0 答错的有 39 题，反过来有 34 题。两组最终只相差 5 题，即 1.0 个百分点。

R2 比 R1 平均少用 23.2% 的轮次，执行准确率也低 2.2 个百分点。这里的轮数按 SQL 工具调用计，每轮还包含模型检查，无法据此估算端到端延迟。

## 在本地核对结果

在仓库根目录用 Python 3.11 运行以下命令。只用标准库，无需联网、GPU、模型或 Spider 数据。

```bash
python -B scripts/verify_results.py
```

脚本从 [29 组结果计数](results/outcomes.csv) 重算表中的指标，逐组调用奖励函数，检查与原始 [CSV](results/completed/sql_r0_r1_r2_final.csv) 和 [JSON](results/completed/sql_r0_r1_r2_final.json) 是否一致，再核对 [跨组配对计数](results/paired.csv)。成功时最后一行如下。

```text
OK: 29 grouped outcomes, 1500 evaluations, CSV/JSON and rewards agree.
```

公开数据由 1,500 条验证记录分组得到，仅含计数和数值状态，不含题目、答案、样本标识、预测 SQL 或模型权重。离线检查能验证数值的一致性。独立判定每条查询是否正确需要重新取得数据并运行评测。

## Agent 怎样决定是否改写

1. **生成**　Agent 读取问题和表结构，生成第一条 SQL。参考 SQL 只供评测器使用。
2. **执行**　在 SQLite 数据库的临时副本上执行，用结果或报错作为反馈。
3. **检查**　LangGraph 检查节点决定结束或改写。改写后重新执行，达到三轮时强制结束。
4. **评估**　记录首条和最终 SQL 的结果匹配情况、末次工具状态和总轮数。用最终结果计算回报。

令 `C` 为最终查询结果与参考结果是否匹配，`E` 为末次工具是否报告成功，二者均取 0 或 1。令 `T` 为实际使用的 SQL 轮数。

| 方案 | 训练回报 | 如何理解 |
| --- | --- | --- |
| R0 | `C` | 只有结果匹配能得分 |
| R1 | `C + 0.075 × E` | 结果有误但能执行的查询也有少量得分 |
| R2 | `C + 0.075 × E − 0.02 × max(T − 1, 0)` | 第二、三轮各扣 0.02，首轮免费 |

例如，一条第二轮才改对且工具成功的 SQL，在 R1 得 1.075，在 R2 得 1.055。计入执行准确率时，两者都只算一道正确题。

## 如何解读这些数值

- **可执行率和执行准确率的判据不同。** 工具按返回文本有无 `Error:` 前缀判断，评测器独立执行并比较结果。R0 和 R2 各有 1 条记录被评测器判对、工具标志却为失败。汇总保留这两条记录的原始标志。
- **首轮表现取自训练完成后的模型。** R1 的纠错比例按全部首轮错误计算为 22/200 = 11.0%，按实际继续尝试的首轮错误计算为 22/111 ≈ 19.8%。
- **实验只用了一个种子。** R1 使用每个引擎 512 MiB 的显式 KV 缓存，R0、R2 使用自动预算。R1 与 R0 的逐题双侧精确 McNemar 检验得到执行准确率 `p ≈ 0.640`、可执行率 `p ≈ 0.000198`，未处理数据库内相关性。现有证据不足以把差异完全归因于奖励，也不能推断跨种子收益。

## 代码入口

| 读者想了解的内容 | 文件 |
| --- | --- |
| 奖励实现与参数 | [src/sql_reward.py](src/sql_reward.py) · [configs/rewards.json](configs/rewards.json) |
| Agent 图、执行与轨迹 | [sql_agent.py](vendor/agent-lightning/examples/spider/sql_agent.py) · [本地补丁](patches/) |
| 数据抽样和训练入口 | [prepare_spider.py](scripts/prepare_spider.py) · [run_sql.py](scripts/run_sql.py) |
| 从三份本地日志生成统计 | [summarize_trajectories.py](analysis/summarize_trajectories.py) · [运行说明](docs/REPRODUCING.md) |
| 框架、模型和数据归属 | [第三方说明](THIRD_PARTY_NOTICES.md) · [Agent Lightning 许可证](vendor/agent-lightning/LICENSE) |

训练与评测沿用 Microsoft Agent Lightning 的 Spider 示例、LangGraph 和 VERL。这里的实验改动集中在奖励、轨迹记录、配对统计、训练配置与运行适配。
