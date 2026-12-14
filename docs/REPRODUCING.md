# 如何核对统计和重新运行实验

## 不用 GPU 的核对

在仓库根目录执行 `python -B scripts/verify_results.py`。标准库即可运行。脚本核对以下三种表示。

| 文件 | 每一行的含义 |
| --- | --- |
| [outcomes.csv](../results/outcomes.csv) | 同一奖励方案下，首轮正确、最终正确、末次可执行、轮数、工具调用数和回报均一致的记录合并为一行。`count` 是出现次数 |
| [paired.csv](../results/paired.csv) | 在同一道题上对齐三组结果。按最终正确、末次可执行两个指标分别统计三组 0/1 组合。每个指标的计数之和为 500 |
| [原始 CSV、JSON](../results/completed/) | 每种奖励方案的统计表。`heldout_n` 表示固定的 Spider dev 子集大小 |

例如，`paired.csv` 中 `final_correct,0,1,1,28` 表示 28 道题上 R0 答错、R1 和 R2 都答对。与 `0,1,0` 对应的 11 题相加，得到 R1 相对 R0 多答对的 39 题。反向计数是 34 题，净增加 5 题。

离线脚本用两个方向的计数进行双侧精确 McNemar 检验，只使用不一致的题目，未按数据库聚类。它不会执行模型、加载检查点或重新判分。

## 准备新的训练

下面的命令面向有 GPU 的 Linux 环境。建议使用独立工作目录和隔离的实验环境。训练会执行模型生成的 SQL，只对实验数据库的临时副本运行，避免使用真实业务库或在环境中放置有效服务密钥。

- 参考环境为 Linux x86_64、Python 3.11、CUDA 12、GCC、3 张 20 GiB A100 vGPU。脚本使用三个 GPU 进程与四个 Agent runner，需预留 CPU 内存和检查点磁盘空间。
- [依赖列表](../requirements-core.txt) 记录实验的主要包版本，[环境摘要](../configs/environment_core.json) 供核对。传递依赖没有完全锁定。FlashAttention 安装脚本校验特定 Python、PyTorch 和 CUDA 组合的 wheel。
- 从仓库根目录开一个新的 Bash 会话，确保 `python` 指向 Python 3.11。环境准备会下载 Python 包、FlashAttention、Spider 压缩包和 Qwen 模型。只做离线核对时无需安装。

```bash
export WORK_ROOT="$PWD/.runtime"
source scripts/env.sh
bash scripts/install_env.sh
.venv/bin/python scripts/prepare_spider.py
.venv/bin/python scripts/prepare_model_coder.py
```

[数据准备脚本](../scripts/prepare_spider.py) 从 Spider dev 的 1,034 道题里用 `sample(n=500, random_state=0)` 取样。正式验证读取 `test_dev_500.parquet`。先检查来源和缓存再处理校验失败，数据来源与模型修订见 [第三方说明](../THIRD_PARTY_NOTICES.md)。

## 单步试跑与正式训练

```bash
export SQL_GPU_IDS=0,1,2
bash scripts/launch_sql.sh r0 --smoke
```

试跑会训练一步、验证一题。查看 `logs/sql_r0_official_smoke/train.log`，确认资源和环境可用后，在同一个 Bash 会话按需顺序执行各组。正式训练写入独立的日志和检查点目录。

```bash
bash scripts/launch_sql.sh r0
bash scripts/launch_sql.sh r1
bash scripts/launch_sql.sh r2
```

[训练入口](../scripts/run_sql.py) 固定种子 42、训练 batch 9、每题采样 4 次、训练 120 步，每 20 步保存检查点。训练适配器 `agent_match=None` 会捕获包括检查节点在内的有效模型调用。提示和回复上限分别为 2,048、768 token，单次模型调用上限 512 token。表结构和执行反馈各截断到 2,048 **字符**。

R1 启动器默认向每个 vLLM 引擎传递 536,870,912 字节的 KV 缓存预算。R0 和 R2 由 vLLM 按显存占比自动估计。复核原实验设置时保持 `SQL_VLLM_KV_CACHE_BYTES` 未设置。各组清单写到 `results/manifests/`，其他参数见 [训练配置](../configs/training_profile.json)。

评测器使用 `eval_exec_match`，参数为 `plug_value=False`、`keep_distinct=False`。训练后首条和最终 SQL 都在同一评测协议下打分。另有 [检查点评测入口](../scripts/run_sql_eval.py) 可以指定轮数上限，公开结果均采用上限 3，没有完成的轮数消融结论。

## 从本地日志生成两张计数表

确保三组训练均已结束、训练清单状态均为 `done`，且均保存了第 120 步的验证记录。在仓库根目录执行以下命令。

```bash
python -B analysis/summarize_trajectories.py \
  --r0 logs/sql_r0_official/trajectories.jsonl \
  --r1 logs/sql_r1_executable/trajectories.jsonl \
  --r2 logs/sql_r2_efficiency/trajectories.jsonl \
  --output results/local-run
```

脚本读取各组 `mode=val` 的最后 500 条，检查分组标记、题目唯一性和跨组题集是否一致。它拒绝不足一整轮或带残缺验证轮的日志。关联键 `(db_id, question)` 仅用于本地对齐。输出目录需为新目录，生成 `outcomes.csv` 和 `paired.csv`，可与 [公开计数表](../results/) 对照。聚合前的轨迹、训练日志和本地清单含问题文本、预测或机器路径，请保留在本地。

训练命令按原运行配置整理。公开包的离线核验不覆盖依赖安装和 GPU 重训。
